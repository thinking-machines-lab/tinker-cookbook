"""Tests for RolloutLoop: the parent of EnvGroupBuilder, implemented directly by
rollout runners that drive a whole group themselves."""

from __future__ import annotations

import asyncio
import pickle
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import MagicMock

import chz
import pytest
import tinker

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.completers import (
    StopCondition,
    TinkerTokenCompleter,
    TokenCompleter,
    TokensWithLogprobs,
)
from tinker_cookbook.distillation.datasets import CompositeDataset
from tinker_cookbook.eval.benchmarks._types import BenchmarkResult
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl.async_training_test import (
    _FakeTrainingClient,
    _Harness,
    _UnusedDatasetBuilder,
)
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.dataset_utils import EpochCycledRLDataset
from tinker_cookbook.rl.interleaved import InterleavedRLDatasetBuilder
from tinker_cookbook.rl.metric_util import (
    RLTestSetEvaluator,
    compute_trajectory_metrics,
    dataset_to_env_group_builders,
    dataset_to_rollout_loops,
)
from tinker_cookbook.rl.rollout_error_metrics_test import (
    MODES,
    _rollout_error_metrics,
    _run_training_loop,
)
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_presets import agentic
from tinker_cookbook.rl.rollout_settings import (
    with_default_rollout_settings,
    with_rollout_settings,
)
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RetryOnFailure
from tinker_cookbook.rl.rollouts import (
    RolloutErrorCounter,
    do_group_rollout,
    do_group_rollout_and_filter_constant_reward,
    set_rollout_executor,
)
from tinker_cookbook.rl.train import (
    AsyncConfig,
    Config,
    WrappedTrajectoryGroup,
    do_async_training,
    do_sync_training,
    prepare_minibatch,
    rollout_usage,
)
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    RolloutError,
    RolloutLoop,
    StepResult,
    StopReason,
    Trajectory,
    TrajectoryGroup,
    Transition,
)
from tinker_cookbook.utils import logtree, ml_log

# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


def _external_trajectory(
    reward: float,
    *,
    stop_reason: str | None = StopReason.COMPLETED,
    sequence_id: str | None = "seq-1",
    prompt_cache_hit_tokens: int = 2,
    sampler_stop_reason: tinker.StopReason = "stop",
) -> Trajectory:
    """Build a multi-turn trajectory like the ones an external runner captures."""
    t1 = Transition(
        ob=tinker.ModelInput.from_ints([10, 11, 12]),
        ac=TokensWithLogprobs(
            tokens=[20, 21],
            maybe_logprobs=[-0.1, -0.2],
            stop_reason=sampler_stop_reason,
            sequence_id=f"{sequence_id}-t1" if sequence_id else None,
            prompt_cache_hit_tokens=0,
        ),
        reward=0.0,
        episode_done=False,
        metrics={"turn_latency_s": 0.5},
    )
    t2 = Transition(
        ob=tinker.ModelInput.from_ints([10, 11, 12, 20, 21, 30]),
        ac=TokensWithLogprobs(
            tokens=[40, 41],
            maybe_logprobs=[-0.3, -0.4],
            stop_reason=sampler_stop_reason,
            sequence_id=f"{sequence_id}-t2" if sequence_id else None,
            prompt_cache_hit_tokens=prompt_cache_hit_tokens,
        ),
        reward=reward,
        episode_done=True,
        metrics={"tests_passed": 1.0 if reward > 0 else 0.0},
    )
    return Trajectory(
        transitions=[t1, t2],
        final_ob=tinker.ModelInput.empty(),
        stop_reason=stop_reason,
    )


class _DummyPolicy(TokenCompleter):
    async def __call__(
        self,
        model_input: tinker.ModelInput,
        stop: StopCondition,
        *,
        max_tokens: int | None = None,
    ) -> TokensWithLogprobs:
        return TokensWithLogprobs(
            tokens=[42, 43],
            maybe_logprobs=[-0.5, -0.6],
            stop_reason="stop",
            sequence_id="dummy-seq",
            prompt_cache_hit_tokens=1,
        )


@dataclass
class _PickleableLoop(RolloutLoop):
    """Module-level RolloutLoop to verify picklability and executor dispatch."""

    rewards: tuple[float, ...]
    tags: tuple[str, ...] = ("harbor",)

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        trajs = [
            _external_trajectory(r, sequence_id=f"trial-{i}") for i, r in enumerate(self.rewards)
        ]
        return TrajectoryGroup(
            trajectories_G=trajs,
            final_rewards_G=[0.0] * len(trajs),
            metrics_G=[{"trial_idx": i} for i in range(len(trajs))],
        )

    def logging_tags(self) -> list[str]:
        return list(self.tags)


class _ExternalRolloutLoop(RolloutLoop):
    """Configurable rollout loop that returns a prebuilt group or raises."""

    def __init__(
        self,
        group: TrajectoryGroup | None = None,
        *,
        error: Exception | None = None,
        tags: list[str] | None = None,
        cleanup_delay: float = 0.0,
        run_delay: float = 0.0,
    ):
        self._group = group
        self._error = error
        self._tags = tags or ["harbor", "external"]
        self._cleanup_delay = cleanup_delay
        self._run_delay = run_delay
        self.received_policies: list[TokenCompleter] = []
        self.cleanup_calls = 0
        self.run_started = asyncio.Event()
        self.cleanup_started = asyncio.Event()
        self.cleanup_finished = False

    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        self.received_policies.append(policy)
        self.run_started.set()
        if self._run_delay > 0:
            await asyncio.sleep(self._run_delay)
        if self._error is not None:
            raise self._error
        assert self._group is not None
        return self._group

    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        self.cleanup_started.set()
        if self._cleanup_delay > 0:
            await asyncio.sleep(self._cleanup_delay)
        self.cleanup_finished = True

    def logging_tags(self) -> list[str]:
        return list(self._tags)


class _SimpleEnv(Env):
    def __init__(self, reward: float, fail: bool = False):
        self._reward = reward
        self._fail = fail

    async def initial_observation(self) -> tuple[tinker.ModelInput, StopCondition]:
        return tinker.ModelInput.from_ints([1, 2]), ["<stop>"]

    async def step(self, action: list[int], *, extra: Any = None) -> StepResult:
        if self._fail:
            raise RuntimeError("env step failed")
        return StepResult(
            reward=self._reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=[],
        )


class _SimpleEnvGroupBuilder(EnvGroupBuilder):
    def __init__(self, rewards: list[float], tags: list[str] | None = None):
        self._rewards = rewards
        self._tags = tags or ["python_env"]

    async def make_envs(self) -> Sequence[Env]:
        return [_SimpleEnv(r) for r in self._rewards]

    def logging_tags(self) -> list[str]:
        return list(self._tags)


class _GradedEnvGroupBuilder(_SimpleEnvGroupBuilder):
    """EnvGroupBuilder with a group grader; the last ``num_failing`` envs raise in step()."""

    def __init__(self, rewards: list[float], grader_delay: float = 0.0, num_failing: int = 0):
        super().__init__(rewards)
        self._grader_delay = grader_delay
        self._num_failing = num_failing
        self.grader_calls = 0
        self.cleanup_calls = 0

    async def make_envs(self) -> Sequence[Env]:
        num_ok = len(self._rewards) - self._num_failing
        return [_SimpleEnv(r, fail=i >= num_ok) for i, r in enumerate(self._rewards)]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        self.grader_calls += 1
        if self._grader_delay > 0:
            await asyncio.sleep(self._grader_delay)
        return [(0.5, {"graded": 1.0}) for _ in trajectory_group]

    async def cleanup(self) -> None:
        self.cleanup_calls += 1


class _ListDataset(RLDataset):
    def __init__(self, batches: Sequence[Sequence[RolloutLoop]]):
        self._batches = [list(b) for b in batches]

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        return self._batches[index]

    def __len__(self) -> int:
        return len(self._batches)


class _FakeTokenizer:
    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(t) for t in tokens)


# ---------------------------------------------------------------------------
# Core do_group_rollout and do_group_rollout_and_filter_constant_reward
# ---------------------------------------------------------------------------


class TestExternalRolloutLoop:
    def test_do_group_rollout_preserves_metadata_and_downstream_data(self, tmp_path):
        """Harbor-like TrajectoryGroup flows through do_group_rollout, logtree,
        rollout_usage, and assemble_training_data with provenance intact."""
        raw_group = TrajectoryGroup(
            trajectories_G=[
                _external_trajectory(
                    1.0, sequence_id="s-pass", prompt_cache_hit_tokens=5, sampler_stop_reason="stop"
                ),
                _external_trajectory(
                    0.0,
                    sequence_id="s-fail",
                    prompt_cache_hit_tokens=3,
                    sampler_stop_reason="length",
                ),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{"trial": 0}, {"trial": 1}],
            rollout_errors=[RolloutError("TimeoutError", "trial 2 timed out")],
        )
        builder = _ExternalRolloutLoop(raw_group, tags=["harbor"])
        policy = _DummyPolicy()

        trace_path = str(tmp_path / "trace.html")
        with logtree.init_trace("test", path=trace_path) as trace:
            result = asyncio.run(do_group_rollout(builder, policy))

        assert builder.received_policies == [policy]
        assert builder.cleanup_calls == 1
        assert result.get_total_rewards() == [1.0, 0.0]
        assert result.metrics_G == [{"trial": 0}, {"trial": 1}]
        assert result.rollout_errors == [RolloutError("TimeoutError", "trial 2 timed out")]

        # Verify TokensWithLogprobs metadata is preserved verbatim
        ac0 = result.trajectories_G[0].transitions[1].ac
        ac1 = result.trajectories_G[1].transitions[1].ac
        assert ac0.sequence_id == "s-pass-t2"
        assert ac0.prompt_cache_hit_tokens == 5
        assert ac0.stop_reason == "stop"
        assert ac1.sequence_id == "s-fail-t2"
        assert ac1.prompt_cache_hit_tokens == 3
        assert ac1.stop_reason == "length"

        # Logtree logged Trajectory Details
        trace_dict = trace.to_dict()
        assert "Trajectory Details" in str(trace_dict)

        # RolloutErrorCounter ingests partial errors from TrajectoryGroup
        counter = RolloutErrorCounter()
        counter.ingest(result)
        assert counter.get_metrics() == {
            "rollout_errors/TimeoutError": 1.0,
            "rollout_errors/total": 1.0,
            "rollout_errors/groups_skipped": 0.0,
        }

        # Cost usage and training datum assembly (including provenance spans) work
        usage = rollout_usage([result])
        assert usage.sampled == 8
        assert usage.prefill_cached == 8
        assert usage.prefill_uncached == 10

        advantages = compute_advantages([result])
        data_D, _ = assemble_training_data([result], advantages, include_provenance=True)
        assert len(data_D) == 2
        assert all(d.loss_fn_input_spans is not None for d in data_D)

    def test_filter_constant_reward_passes_tinker_completer_and_filters(self):
        sampling_client = MagicMock(spec=tinker.SamplingClient)
        varied = TrajectoryGroup(
            trajectories_G=[
                _external_trajectory(1.0, sequence_id="a"),
                _external_trajectory(0.0, sequence_id="b"),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        builder = _ExternalRolloutLoop(varied)

        kept = asyncio.run(
            do_group_rollout_and_filter_constant_reward(
                sampling_client,
                builder,
                max_tokens=2048,
                temperature=0.7,
                do_remove_constant_reward_groups=True,
                enable_logging=False,
            )
        )
        assert kept is not None
        assert kept.get_total_rewards() == [1.0, 0.0]
        assert len(builder.received_policies) == 1
        completer = builder.received_policies[0]
        assert isinstance(completer, TinkerTokenCompleter)
        assert completer.sampling_client is sampling_client
        assert completer.max_tokens == 2048
        assert completer.temperature == 0.7

        constant = TrajectoryGroup(
            trajectories_G=[
                _external_trajectory(1.0, sequence_id="c"),
                _external_trajectory(1.0, sequence_id="d"),
            ],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}, {}],
        )
        filtered = asyncio.run(
            do_group_rollout_and_filter_constant_reward(
                sampling_client,
                _ExternalRolloutLoop(constant),
                max_tokens=2048,
                temperature=1.0,
                do_remove_constant_reward_groups=True,
                enable_logging=False,
            )
        )
        assert filtered is None

    def test_mismatched_trajectory_group_lengths_raise(self):
        bad_group = TrajectoryGroup(
            trajectories_G=[_external_trajectory(1.0)],
            final_rewards_G=[0.0, 0.0],
            metrics_G=[{}],
        )
        builder = _ExternalRolloutLoop(bad_group)
        with pytest.raises(ValueError, match="TrajectoryGroup field lengths must match"):
            asyncio.run(do_group_rollout(builder, _DummyPolicy()))
        assert builder.cleanup_calls == 1

    @pytest.mark.parametrize("missing", [-1, 0.5, float("nan"), True])
    def test_invalid_missing_count_respects_group_error_policy(self, missing: object):
        group = TrajectoryGroup(
            [_external_trajectory(1.0)], [0.0], [{}], num_missing_trajectories=cast(int, missing)
        )
        dataset = _ListDataset([[_ExternalRolloutLoop(group)]])
        evaluator = RLTestSetEvaluator(dataset, max_tokens=4)
        with pytest.raises(ValueError, match="num_missing_trajectories"):
            asyncio.run(evaluator.eval_token_completer(_DummyPolicy()))

        tolerant = RLTestSetEvaluator(dataset, max_tokens=4, catch_group_errors=True)
        metrics = asyncio.run(tolerant.eval_token_completer(_DummyPolicy()))
        assert metrics["test/rollout_errors/groups_skipped"] == 1
        assert metrics["test/env/all/by_group/trajectory_coverage"] == 0.0

    def test_group_is_returned_as_the_loop_built_it(self):
        """A rollout loop owns its grading, including how limit-stopped
        trajectories are rewarded: do_group_rollout does not adjust the group."""
        original = TrajectoryGroup(
            trajectories_G=[
                _external_trajectory(1.0, stop_reason=StopReason.MAX_TURNS),
                _external_trajectory(0.0, stop_reason=StopReason.ROLLOUT_TIMEOUT),
            ],
            final_rewards_G=[0.0, 0.7],
            metrics_G=[{"existing": 1.0}, {"existing": 2.0}],
        )
        result = asyncio.run(do_group_rollout(_ExternalRolloutLoop(original), _DummyPolicy()))
        assert result is original
        assert result.get_total_rewards() == [1.0, 0.7]
        assert result.metrics_G == [{"existing": 1.0}, {"existing": 2.0}]

    def test_parent_type_has_no_rollout_settings(self):
        assert RolloutLoop.__abstractmethods__ == frozenset({"run"})
        assert not hasattr(RolloutLoop, "rollout_strategy")
        assert not hasattr(RolloutLoop, "termination_policy")
        assert not hasattr(RolloutLoop, "make_envs")


# ---------------------------------------------------------------------------
# EnvGroupBuilder as a RolloutLoop
# ---------------------------------------------------------------------------


class TestEnvGroupBuilderIsRolloutLoop:
    def test_env_group_builder_subclasses_rollout_loop(self):
        assert issubclass(EnvGroupBuilder, RolloutLoop)
        assert EnvGroupBuilder.__abstractmethods__ == frozenset({"make_envs"})

    def test_run_rolls_out_envs_and_grades_without_cleanup(self):
        builder = _GradedEnvGroupBuilder([1.0, 0.0])
        group = asyncio.run(builder.run(_DummyPolicy()))
        assert len(group.trajectories_G) == 2
        assert group.final_rewards_G == [0.5, 0.5]
        assert group.metrics_G == [{"graded": 1.0}, {"graded": 1.0}]
        assert group.get_total_rewards() == [1.5, 0.5]
        assert builder.cleanup_calls == 0

    def test_do_group_rollout_matches_run_and_cleans_up(self):
        builder = _GradedEnvGroupBuilder([1.0, 0.0])
        group = asyncio.run(do_group_rollout(builder, _DummyPolicy()))
        assert group.get_total_rewards() == [1.5, 0.5]
        assert builder.cleanup_calls == 1

    def test_run_applies_the_builders_own_strategy(self):
        failing = _GradedEnvGroupBuilder([1.0, 0.0], num_failing=1)
        with pytest.raises(RuntimeError, match="env step failed"):
            asyncio.run(failing.run(_DummyPolicy()))

        tolerant = with_rollout_settings(
            _GradedEnvGroupBuilder([1.0, 0.0], num_failing=1),
            strategy=MinViableGroup(min_successful=1, max_retries=0),
        )
        group = asyncio.run(tolerant.run(_DummyPolicy()))
        assert group.get_total_rewards() == [1.5]
        assert [e.error_type for e in group.rollout_errors] == ["RuntimeError"]

    def test_run_applies_the_builders_own_termination_policy(self):
        unbounded = _GradedEnvGroupBuilder([1.0], grader_delay=0.1)
        assert asyncio.run(unbounded.run(_DummyPolicy())).final_rewards_G == [0.5]

        bounded = with_rollout_settings(
            _GradedEnvGroupBuilder([1.0], grader_delay=0.1),
            termination=TerminationRewardPolicy(grader_timeout_seconds=0.01),
        )
        with pytest.raises(TimeoutError):
            asyncio.run(bounded.run(_DummyPolicy()))


# ---------------------------------------------------------------------------
# Rollout settings apply to EnvGroupBuilder only
# ---------------------------------------------------------------------------


class TestRolloutSettingsSkipOtherLoops:
    def test_default_rollout_settings_leave_other_loops_untouched(self):
        """The training loop's model defaults (here: the ones Inkling models
        get) wrap env group builders and pass every other loop through."""
        external = _PickleableLoop(rewards=(1.0, 0.0))
        env_builder = _SimpleEnvGroupBuilder([1.0, 0.0])
        default_strategy = MinViableGroup()
        dataset = with_default_rollout_settings(
            _ListDataset([[external, env_builder]]),
            strategy=default_strategy,
            termination=agentic().termination,
        )
        got_external, got_env = dataset.get_batch(0)
        assert got_external is external
        assert isinstance(got_env, EnvGroupBuilder)
        assert got_env.rollout_strategy() is default_strategy
        assert got_env.termination_policy() == agentic().termination

    def test_deprecated_overrides_with_another_loop_raise(self):
        """strategy / termination cannot apply to a loop that runs its own
        rollouts, so the deprecated arguments fail loudly instead of being ignored."""
        loop = _ExternalRolloutLoop(
            TrajectoryGroup(
                trajectories_G=[_external_trajectory(1.0)], final_rewards_G=[0.0], metrics_G=[{}]
            )
        )
        with (
            pytest.warns(DeprecationWarning, match=r"do_group_rollout\(strategy="),
            pytest.raises(TypeError, match="apply only to an EnvGroupBuilder"),
        ):
            asyncio.run(
                do_group_rollout(loop, _DummyPolicy(), strategy=RetryOnFailure(max_retries=1))
            )
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(TypeError, match="apply only to an EnvGroupBuilder"),
        ):
            asyncio.run(
                do_group_rollout_and_filter_constant_reward(
                    MagicMock(spec=tinker.SamplingClient),
                    loop,
                    max_tokens=8,
                    temperature=1.0,
                    do_remove_constant_reward_groups=False,
                    termination=TerminationRewardPolicy(zero_reward_on_limit=True),
                )
            )
        with (
            pytest.warns(DeprecationWarning, match=r"RLTestSetEvaluator\(strategy="),
            pytest.raises(TypeError, match="apply only to an EnvGroupBuilder"),
        ):
            RLTestSetEvaluator(_ListDataset([[loop]]), max_tokens=8, strategy=MinViableGroup())
        assert loop.received_policies == []

    def test_deprecated_dataset_to_env_group_builders_alias(self):
        loops = [_PickleableLoop(rewards=(1.0,)), _SimpleEnvGroupBuilder([1.0])]
        dataset = _ListDataset([loops[:1], loops[1:]])
        assert dataset_to_rollout_loops(dataset) == loops
        with pytest.warns(DeprecationWarning, match="dataset_to_env_group_builders"):
            assert dataset_to_env_group_builders(dataset) == loops


# ---------------------------------------------------------------------------
# Error tolerance & RolloutErrorCounter
# ---------------------------------------------------------------------------


class TestErrorTolerance:
    def test_run_error_propagates_by_default(self):
        sampling_client = MagicMock(spec=tinker.SamplingClient)
        builder = _ExternalRolloutLoop(error=RuntimeError("harbor job failed"))

        with pytest.raises(RuntimeError, match="harbor job failed"):
            asyncio.run(
                do_group_rollout_and_filter_constant_reward(
                    sampling_client,
                    builder,
                    max_tokens=128,
                    temperature=1.0,
                    do_remove_constant_reward_groups=False,
                    enable_logging=False,
                )
            )
        assert builder.cleanup_calls == 1

    def test_catch_group_errors_skips_the_group_and_counts_it(self):
        sampling_client = MagicMock(spec=tinker.SamplingClient)
        builder = _ExternalRolloutLoop(error=RuntimeError("harbor job crashed"))

        result = asyncio.run(
            do_group_rollout_and_filter_constant_reward(
                sampling_client,
                builder,
                max_tokens=128,
                temperature=1.0,
                do_remove_constant_reward_groups=False,
                enable_logging=False,
                catch_group_errors=True,
            )
        )
        assert result is None
        assert builder.cleanup_calls == 1

        counter = RolloutErrorCounter()
        counter.ingest(result)
        assert counter.get_metrics() == {
            "rollout_errors/total": 0.0,
            "rollout_errors/groups_skipped": 1.0,
        }

    def test_all_trajectories_failed_error_returns_none(self):
        sampling_client = MagicMock(spec=tinker.SamplingClient)
        builder = _ExternalRolloutLoop(error=AllTrajectoriesFailedError("0/4 succeeded"))

        result = asyncio.run(
            do_group_rollout_and_filter_constant_reward(
                sampling_client,
                builder,
                max_tokens=128,
                temperature=1.0,
                do_remove_constant_reward_groups=False,
                enable_logging=False,
            )
        )
        assert result is None
        assert builder.cleanup_calls == 1


# ---------------------------------------------------------------------------
# Shielded cleanup on success, error, and cancellation
# ---------------------------------------------------------------------------


class TestShieldedCleanup:
    def test_cleanup_runs_on_cancellation_during_run(self):
        builder = _ExternalRolloutLoop(
            group=TrajectoryGroup(
                trajectories_G=[_external_trajectory(1.0)],
                final_rewards_G=[0.0],
                metrics_G=[{}],
            ),
            run_delay=10.0,
            cleanup_delay=0.03,
        )

        async def run() -> None:
            task = asyncio.create_task(do_group_rollout(builder, _DummyPolicy()))
            await builder.run_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert builder.cleanup_calls == 1
        assert builder.cleanup_finished

    def test_cleanup_finishes_even_when_cancelled_repeatedly_during_cleanup(self):
        builder = _ExternalRolloutLoop(
            group=TrajectoryGroup(
                trajectories_G=[_external_trajectory(1.0)],
                final_rewards_G=[0.0],
                metrics_G=[{}],
            ),
            cleanup_delay=0.05,
        )

        async def run() -> None:
            task = asyncio.create_task(do_group_rollout(builder, _DummyPolicy()))
            await builder.cleanup_started.wait()
            task.cancel()
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert builder.cleanup_calls == 1
        assert builder.cleanup_finished


# ---------------------------------------------------------------------------
# Pickling & rollout executor dispatch
# ---------------------------------------------------------------------------


class TestPickleAndExecutor:
    def test_pickle_roundtrip_and_executor_dispatch(self):
        builder = _PickleableLoop(rewards=(1.0, 0.0), tags=("harbor",))
        roundtripped = pickle.loads(pickle.dumps(builder))
        assert roundtripped == builder

        sampling_client = MagicMock(spec=tinker.SamplingClient)
        with ThreadPoolExecutor(max_workers=1) as executor:
            set_rollout_executor(executor)
            try:
                result = asyncio.run(
                    do_group_rollout_and_filter_constant_reward(
                        sampling_client,
                        builder,
                        max_tokens=256,
                        temperature=0.8,
                        do_remove_constant_reward_groups=True,
                        enable_logging=False,
                    )
                )
            finally:
                set_rollout_executor(None)

        assert result is not None
        assert result.get_total_rewards() == [1.0, 0.0]


# ---------------------------------------------------------------------------
# InterleavedRLDataset, EpochCycledRLDataset, RLTestSetEvaluator, train helpers
# ---------------------------------------------------------------------------


class TestDatasetAndEvaluatorIntegration:
    def test_interleaved_dataset_mixes_env_group_builders_and_other_loops(self):
        @chz.chz
        class _EnvSourceBuilder(RLDatasetBuilder):
            async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
                builders: list[EnvGroupBuilder] = [
                    _SimpleEnvGroupBuilder([1.0, 0.0], tags=["python_env"]) for _ in range(4)
                ]
                return _ListDataset([builders[:2], builders[2:]]), None

        @chz.chz
        class _ExternalSourceBuilder(RLDatasetBuilder):
            async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
                builders: list[RolloutLoop] = [
                    _PickleableLoop(rewards=(1.0, 0.0), tags=("harbor",)) for _ in range(4)
                ]
                return _ListDataset([builders[:2], builders[2:]]), None

        interleaved_builder = InterleavedRLDatasetBuilder(
            sources=[_EnvSourceBuilder(), _ExternalSourceBuilder()],
            weights=[0.5, 0.5],
            groups_per_batch=6,
            total_batches=2,
            seed=42,
        )
        train_ds, _ = asyncio.run(interleaved_builder())
        batch = train_ds.get_batch(0)

        assert any(isinstance(b, EnvGroupBuilder) for b in batch)
        assert any(not isinstance(b, EnvGroupBuilder) for b in batch)

        policy = _DummyPolicy()

        async def run_batch() -> tuple[list[TrajectoryGroup], list[tinker.Datum], dict[str, Any]]:
            groups = list(await asyncio.gather(*(do_group_rollout(b, policy) for b in batch)))
            wrapped = [
                WrappedTrajectoryGroup(trajectory_group=g, rollout_loop=b, sampling_client_step=0)
                for b, g in zip(batch, groups, strict=True)
            ]
            assert len(wrapped) == len(batch)
            datums, metrics, _usage = await prepare_minibatch(
                rollout_loops_P=batch,
                trajectory_groups_P=groups,
                tokenizer=_FakeTokenizer(),  # type: ignore[arg-type]
                kl_reference_client=None,
                kl_penalty_coef=0.0,
                kl_discount_factor=0.0,
            )
            return groups, datums, metrics

        groups, datums, metrics = asyncio.run(run_batch())
        assert len(groups) == 6
        assert len(datums) > 0
        assert "env/python_env/reward/total" in metrics
        assert "env/harbor/reward/total" in metrics
        assert metrics["env/all/reward/total"] == pytest.approx(0.5)

        # Also verify direct compute_trajectory_metrics with tags from both
        tag_metrics = compute_trajectory_metrics(groups, [b.logging_tags() for b in batch])
        assert "env/python_env/reward/total" in tag_metrics
        assert "env/harbor/reward/total" in tag_metrics

    def test_epoch_cycled_dataset_with_rollout_loops(self):
        inner = _ListDataset(
            [
                [_PickleableLoop(rewards=(1.0, 0.0), tags=("harbor",))],
                [_PickleableLoop(rewards=(0.0, 1.0), tags=("harbor",))],
            ]
        )
        cycled = EpochCycledRLDataset(inner, num_epochs=2)
        assert len(cycled) == 4
        assert cycled.get_batch(0) == cycled.get_batch(2)
        assert cycled.get_batch(1) == cycled.get_batch(3)

    def test_rl_test_set_evaluator_evaluates_rollout_loops(self):
        class _EvalRolloutLoop(RolloutLoop):
            def __init__(self, reward: float, tags: list[str], fail: bool = False):
                self.reward = reward
                self._tags = tags
                self.fail = fail
                self.cleaned_resource: str | None = None

            async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
                self.cleaned_resource = f"job-{self.reward}"
                if self.fail:
                    raise RuntimeError("eval sandbox down")
                return TrajectoryGroup(
                    trajectories_G=[_external_trajectory(self.reward)],
                    final_rewards_G=[0.0],
                    metrics_G=[{}],
                )

            async def cleanup(self) -> None:
                self.cleaned_resource = None

            def logging_tags(self) -> list[str]:
                return list(self._tags)

        b1 = _EvalRolloutLoop(1.0, ["harbor", "easy"])
        b2 = _EvalRolloutLoop(0.0, ["harbor", "hard"])
        ds = _ListDataset([[b1, b2]])

        evaluator = RLTestSetEvaluator(ds, max_tokens=256, name="harbor_val")
        metrics = asyncio.run(evaluator.eval_token_completer(_DummyPolicy()))

        assert metrics["harbor_val/env/all/reward/total"] == pytest.approx(0.5)
        assert metrics["harbor_val/env/easy/reward/total"] == pytest.approx(1.0)
        assert metrics["harbor_val/env/hard/reward/total"] == pytest.approx(0.0)
        assert isinstance(evaluator.last_result, BenchmarkResult)
        assert evaluator.last_result.num_examples == 2
        assert evaluator.last_result.num_correct == 1
        assert evaluator.last_result.num_errors == 0
        assert evaluator.last_result.score == pytest.approx(0.5)

        # With catch_group_errors, eval skips the failing loop and counts num_errors
        ds_with_fail = _ListDataset(
            [
                [
                    _EvalRolloutLoop(1.0, ["harbor"]),
                    _EvalRolloutLoop(0.0, ["harbor"], fail=True),
                ]
            ]
        )
        tolerant_eval = RLTestSetEvaluator(
            ds_with_fail,
            max_tokens=256,
            name="harbor_tolerant",
            catch_group_errors=True,
        )
        tolerant_metrics = asyncio.run(tolerant_eval.eval_token_completer(_DummyPolicy()))
        assert tolerant_metrics["harbor_tolerant/env/all/reward/total"] == pytest.approx(1.0)
        assert tolerant_eval.last_result is not None
        assert tolerant_eval.last_result.num_examples == 2
        assert tolerant_eval.last_result.num_correct == 1
        assert tolerant_eval.last_result.num_errors == 1

        # Executor path via __call__
        sampling_client = MagicMock(spec=tinker.SamplingClient)
        with ThreadPoolExecutor(max_workers=2) as executor:
            set_rollout_executor(executor)
            try:
                exec_metrics = asyncio.run(evaluator(sampling_client))
            finally:
                set_rollout_executor(None)
        assert exec_metrics["harbor_val/env/all/reward/total"] == pytest.approx(0.5)

    def test_rl_test_set_evaluator_isolates_overlapping_evals(self):
        """Overlapping evaluations shallow-copy RolloutLoop instances so
        per-eval state assigned in run for cleanup stays separate."""
        released: list[int] = []
        next_id = 0
        first_started = asyncio.Event()
        allow_first_finish = asyncio.Event()

        class _OverlappingBuilder(RolloutLoop):
            def __init__(self) -> None:
                self._job_id: int | None = None

            async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
                nonlocal next_id
                next_id += 1
                my_id = next_id
                self._job_id = my_id
                if my_id == 1:
                    first_started.set()
                    await allow_first_finish.wait()
                return TrajectoryGroup(
                    trajectories_G=[_external_trajectory(1.0)],
                    final_rewards_G=[0.0],
                    metrics_G=[{}],
                )

            async def cleanup(self) -> None:
                assert self._job_id is not None
                released.append(self._job_id)

        evaluator = RLTestSetEvaluator(_ListDataset([[_OverlappingBuilder()]]), max_tokens=64)

        async def run() -> None:
            eval1 = asyncio.create_task(evaluator.eval_token_completer(_DummyPolicy()))
            await first_started.wait()
            # Second eval completes while first is still in flight
            await evaluator.eval_token_completer(_DummyPolicy())
            allow_first_finish.set()
            await eval1

        asyncio.run(run())
        assert sorted(released) == [1, 2]

    def test_composite_dataset_supports_rollout_loops(self):
        ds1 = _ListDataset([[_SimpleEnvGroupBuilder([1.0, 0.0], tags=["env"])]])
        ds2 = _ListDataset([[_PickleableLoop(rewards=(1.0, 0.0), tags=("harbor",))]])
        composite = CompositeDataset([ds1, ds2], [1, 1])
        builders, indices = composite.get_batch(0)
        assert len(builders) == 2
        assert isinstance(builders[0], EnvGroupBuilder)
        assert not isinstance(builders[1], EnvGroupBuilder)
        assert indices == [0, 1]


# ---------------------------------------------------------------------------
# End-to-end sync and async training loops with RolloutLoop
# ---------------------------------------------------------------------------


class TestTrainingLoopsWithRolloutLoop:
    def test_sync_and_async_training_loops_run_rollout_loops(self, tmp_path):
        """Both do_sync_training and do_async_training execute a mixed batch of
        EnvGroupBuilder and RolloutLoop through rollout, datum assembly,
        optimizer step, and cleanup."""
        for mode in ("sync", "async"):
            run_dir = tmp_path / mode
            run_dir.mkdir()
            harness = _Harness()
            training_client = _FakeTrainingClient(harness, train_time_s=0.001)
            cleanups: list[str] = []

            class _TrackedExternalBuilder(RolloutLoop):
                def __init__(self, tag: str) -> None:
                    self._tag = tag

                async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
                    return TrajectoryGroup(
                        trajectories_G=[
                            _external_trajectory(1.0, sequence_id=f"{self._tag}-pass"),
                            _external_trajectory(0.0, sequence_id=f"{self._tag}-fail"),
                        ],
                        final_rewards_G=[0.0, 0.0],
                        metrics_G=[{}, {}],
                    )

                async def cleanup(self) -> None:
                    cleanups.append(self._tag)

                def logging_tags(self) -> list[str]:
                    return [self._tag]

            dataset = _ListDataset(
                [
                    [
                        _TrackedExternalBuilder("harbor"),
                        _SimpleEnvGroupBuilder([1.0, 0.0], tags=["python_env"]),
                    ]
                ]
            )
            config = Config(
                learning_rate=1e-5,
                dataset_builder=_UnusedDatasetBuilder(),
                model_name="fake-model",
                recipe_name="rollout_loop_test",
                max_tokens=8,
                log_path=str(run_dir),
                eval_every=0,
                save_every=0,
                num_groups_to_log=0,
                rollout_json_export=False,
                async_config=(
                    AsyncConfig(
                        groups_per_batch=2,
                        sampling_steps_ahead=0,
                        loss_fn="stable_reinforce",
                        inflight_weight_updates=False,
                    )
                    if mode == "async"
                    else None
                ),
            )
            ml_logger = ml_log.setup_logging(
                log_dir=str(run_dir), do_configure_logging_module=False
            )
            try:
                checkpoint_mgr = checkpoint_utils.CheckpointManager(
                    training_client=cast(tinker.TrainingClient, training_client),
                    service_client=cast(tinker.ServiceClient, None),
                    log_path=str(run_dir),
                    save_every=0,
                    store=ml_logger.store,
                )
                loop_fn = do_async_training if mode == "async" else do_sync_training
                asyncio.run(
                    loop_fn(
                        start_batch=0,
                        end_batch=1,
                        num_batches=1,
                        config=config,
                        training_client=cast(tinker.TrainingClient, training_client),
                        kl_reference_client=None,
                        evaluators=[],
                        # As rl.train.main() does for thinkingmachines/Inkling models.
                        dataset=with_default_rollout_settings(
                            dataset,
                            strategy=MinViableGroup(),
                            termination=agentic().termination,
                        ),
                        ml_logger=ml_logger,
                        tokenizer=cast(Any, _FakeTokenizer()),
                        checkpoint_mgr=checkpoint_mgr,
                    )
                )
            finally:
                ml_logger.close()

            assert cleanups == ["harbor"]
            assert harness.optim_steps == 1

    @pytest.mark.parametrize("mode", MODES)
    def test_training_loops_report_a_loops_own_rollout_errors(self, tmp_path, mode):
        """A rollout loop that tolerates a failure records it on
        TrajectoryGroup.rollout_errors. The training loop logs it as
        rollout_errors/* even when group-level errors are not caught (the
        default for models other than thinkingmachines/Inkling)."""
        loop = _ExternalRolloutLoop(
            TrajectoryGroup(
                trajectories_G=[
                    _external_trajectory(1.0, sequence_id="pass"),
                    _external_trajectory(0.0, sequence_id="fail"),
                ],
                final_rewards_G=[0.0, 0.0],
                metrics_G=[{}, {}],
                rollout_errors=[RolloutError("TimeoutError", "trial 2 timed out")],
            )
        )
        harness = _Harness()
        counter, rows = asyncio.run(_run_training_loop(mode, tmp_path, harness, [loop]))

        expected = {
            "rollout_errors/TimeoutError": 1.0,
            "rollout_errors/total": 1.0,
            "rollout_errors/groups_skipped": 0.0,
        }
        assert counter.get_metrics() == expected
        assert _rollout_error_metrics(rows) == expected
        assert harness.optim_steps == 1
        assert loop.cleanup_calls == 1
