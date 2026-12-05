"""Tests for builder-owned rollout settings: ``EnvGroupBuilder.rollout_strategy()`` /
``termination_policy()``, the ``rollout_settings`` helpers, and the deprecated per-call
overrides."""

from __future__ import annotations

import asyncio
import copy
import pickle
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import chz
import pytest
import tinker

from tinker_cookbook.completers import StopCondition, TokenCompleter, TokensWithLogprobs
from tinker_cookbook.rl import train
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator
from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_presets import agentic
from tinker_cookbook.rl.rollout_settings import (
    with_default_rollout_settings,
    with_rollout_settings,
)
from tinker_cookbook.rl.rollout_strategy import (
    FailFast,
    MinViableGroup,
    RetryOnFailure,
    RolloutResult,
    RolloutStrategy,
)
from tinker_cookbook.rl.rollouts import (
    RolloutErrorCounter,
    do_group_rollout,
    do_group_rollout_and_filter_constant_reward,
    set_rollout_executor,
)
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RLDatasetBuilder,
    StepResult,
    StopReason,
    Trajectory,
    Transition,
)

# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------


class _Policy(TokenCompleter):
    async def __call__(
        self,
        model_input: tinker.ModelInput,
        stop: StopCondition,
        *,
        max_tokens: int | None = None,
    ) -> TokensWithLogprobs:
        return TokensWithLogprobs(tokens=[1], maybe_logprobs=[-0.1], stop_reason="stop")


class _Env(Env):
    def __init__(self, reward: float, fail: bool):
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


@dataclass
class _Builder(EnvGroupBuilder):
    """Pickleable builder; the last ``num_failing`` envs raise in ``step()``."""

    rewards: tuple[float, ...] = (1.0, 0.0)
    num_failing: int = 0
    grader_delay: float = 0.0
    task_id: str = "task-0"
    events: list[str] = field(default_factory=list)

    async def make_envs(self) -> Sequence[Env]:
        self.events.append("make_envs")
        num_ok = len(self.rewards) - self.num_failing
        return [_Env(r, fail=i >= num_ok) for i, r in enumerate(self.rewards)]

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        self.events.append("grade")
        if self.grader_delay > 0:
            await asyncio.sleep(self.grader_delay)
        return [(0.5, {"graded": 1.0}) for _ in trajectory_group]

    async def cleanup(self) -> None:
        self.events.append("cleanup")

    def logging_tags(self) -> list[str]:
        return ["fake"]


@dataclass
class _SelfConfiguredBuilder(_Builder):
    """Builder that sets both rollout settings itself."""

    def rollout_strategy(self) -> RolloutStrategy:
        return MinViableGroup(min_successful=1, max_retries=0)

    def termination_policy(self) -> TerminationRewardPolicy:
        return TerminationRewardPolicy(grader_timeout_seconds=0.01)


def _timed_out_trajectory(reward: float) -> Trajectory:
    return Trajectory(
        transitions=[
            Transition(
                ob=tinker.ModelInput.from_ints([1]),
                ac=TokensWithLogprobs(tokens=[2], maybe_logprobs=[-0.1], stop_reason="stop"),
                reward=reward,
                episode_done=True,
            )
        ],
        final_ob=tinker.ModelInput.empty(),
        stop_reason=StopReason.ROLLOUT_TIMEOUT,
    )


class _PrebuiltStrategy(RolloutStrategy):
    """Returns fixed trajectories, bypassing envs and sampling."""

    def __init__(self, trajectories: list[Trajectory]):
        self._trajectories = trajectories

    async def execute(
        self, env_group_builder: EnvGroupBuilder, policy: TokenCompleter
    ) -> RolloutResult:
        return RolloutResult(
            trajectories=self._trajectories,
            envs=[_Env(0.0, fail=False) for _ in self._trajectories],
            errors=[],
        )


class _ListDataset(RLDataset):
    def __init__(self, batches: list[list[EnvGroupBuilder]]):
        self._batches = batches

    def get_batch(self, index: int) -> Sequence[EnvGroupBuilder]:
        return self._batches[index]

    def __len__(self) -> int:
        return len(self._batches)


CLAMP = TerminationRewardPolicy(zero_reward_on_limit=True)


# ---------------------------------------------------------------------------
# EnvGroupBuilder.rollout_strategy() / termination_policy()
# ---------------------------------------------------------------------------


class TestBuilderOwnedSettings:
    def test_defaults_are_unset_and_not_abstract(self):
        builder = _Builder()
        assert builder.rollout_strategy() is None
        assert builder.termination_policy() is None
        assert EnvGroupBuilder.__abstractmethods__ == frozenset({"make_envs"})

    def test_unset_builder_fails_fast_and_keeps_rewards(self):
        group = asyncio.run(do_group_rollout(_Builder(), _Policy()))
        assert group.get_total_rewards() == [1.5, 0.5]

        with pytest.raises(RuntimeError, match="env step failed"):
            asyncio.run(do_group_rollout(_Builder(num_failing=1), _Policy()))

    def test_do_group_rollout_uses_the_builders_own_strategy(self):
        builder = _SelfConfiguredBuilder(num_failing=1)
        group = asyncio.run(do_group_rollout(builder, _Policy()))
        assert group.get_total_rewards() == [1.5]
        assert [e.error_type for e in group.rollout_errors] == ["RuntimeError"]
        assert builder.events[-1] == "cleanup"

    def test_do_group_rollout_uses_the_builders_own_termination_policy(self):
        builder = _SelfConfiguredBuilder(grader_delay=0.2)
        with pytest.raises(TimeoutError):
            asyncio.run(do_group_rollout(builder, _Policy()))
        assert builder.events[-1] == "cleanup"

    def test_termination_policy_clamps_and_skips_grading(self):
        policy = TerminationRewardPolicy(zero_reward_on_limit=True, skip_grading_on_timeout=True)
        inner = _Builder()
        builder = with_rollout_settings(
            inner, strategy=_PrebuiltStrategy([_timed_out_trajectory(1.0)]), termination=policy
        )
        group = asyncio.run(do_group_rollout(builder, _Policy()))
        assert group.get_total_rewards() == [0.0]
        assert group.metrics_G == [{"zero_reward_on_limit": 1.0}]
        assert "grade" not in inner.events


# ---------------------------------------------------------------------------
# with_rollout_settings
# ---------------------------------------------------------------------------


class TestWithRolloutSettings:
    def test_sets_the_given_settings_and_delegates_the_rest(self):
        inner = _Builder()
        strategy = RetryOnFailure(max_retries=2)
        builder = with_rollout_settings(inner, strategy=strategy, termination=CLAMP)

        assert builder.rollout_strategy() is strategy
        assert builder.termination_policy() is CLAMP
        assert builder.logging_tags() == ["fake"]
        group = asyncio.run(do_group_rollout(builder, _Policy()))
        # RetryOnFailure returns trajectories in completion order.
        assert sorted(group.get_total_rewards()) == [0.5, 1.5]
        assert inner.events == ["make_envs", "grade", "cleanup"]

    def test_none_keeps_the_wrapped_builders_setting(self):
        inner = _SelfConfiguredBuilder()
        only_termination = with_rollout_settings(inner, termination=CLAMP)
        assert only_termination.rollout_strategy() == inner.rollout_strategy()
        assert only_termination.termination_policy() is CLAMP

        strategy = RetryOnFailure(max_retries=2)
        only_strategy = with_rollout_settings(inner, strategy=strategy)
        assert only_strategy.rollout_strategy() is strategy
        assert only_strategy.termination_policy() == inner.termination_policy()

    def test_forwards_attributes_of_the_wrapped_builder(self):
        builder = with_rollout_settings(_Builder(task_id="task-7"), termination=CLAMP)
        assert builder.task_id == "task-7"  # type: ignore[attr-defined]
        with pytest.raises(AttributeError):
            _ = builder.no_such_attribute  # type: ignore[attr-defined]

    def test_pickle_roundtrip(self):
        builder = with_rollout_settings(
            _Builder(task_id="task-7"), strategy=RetryOnFailure(max_retries=2), termination=CLAMP
        )
        restored = pickle.loads(pickle.dumps(builder))
        assert restored.rollout_strategy() == RetryOnFailure(max_retries=2)
        assert restored.termination_policy() == CLAMP
        assert restored.task_id == "task-7"

    def test_shallow_copy_copies_the_wrapped_builder(self):
        """RLTestSetEvaluator shallow-copies builders per evaluation; state a copy
        assigns in make_envs() must not land on the original's wrapped builder."""

        class _StatefulBuilder(_Builder):
            sandbox: str | None = None

            async def make_envs(self) -> Sequence[Env]:
                self.sandbox = "sandbox"
                return await super().make_envs()

        inner = _StatefulBuilder()
        builder = with_rollout_settings(inner, termination=CLAMP)
        clone = copy.copy(builder)
        asyncio.run(clone.make_envs())
        assert clone.sandbox == "sandbox"  # type: ignore[attr-defined]
        assert inner.sandbox is None
        assert clone.termination_policy() is CLAMP


# ---------------------------------------------------------------------------
# with_default_rollout_settings
# ---------------------------------------------------------------------------


class TestWithDefaultRolloutSettings:
    def test_nothing_to_fill_returns_the_dataset_itself(self):
        dataset = _ListDataset([[_Builder()]])
        assert with_default_rollout_settings(dataset) is dataset
        assert with_default_rollout_settings(dataset, strategy=None, termination=None) is dataset

    def test_fail_fast_default_survives_an_outer_default(self):
        """FailFast() is an explicit choice, not "unset": once filled in, an
        outer default (such as the one a model gets) does not replace it."""
        inner = with_default_rollout_settings(_ListDataset([[_Builder()]]), strategy=FailFast())
        (builder,) = inner.get_batch(0)
        assert isinstance(builder, EnvGroupBuilder)
        assert builder.rollout_strategy() == FailFast()

        outer = with_default_rollout_settings(inner, strategy=MinViableGroup(), termination=CLAMP)
        (builder,) = outer.get_batch(0)
        assert isinstance(builder, EnvGroupBuilder)
        assert builder.rollout_strategy() == FailFast()
        assert builder.termination_policy() is CLAMP

    def test_fills_only_the_settings_a_builder_leaves_unset(self):
        unset = _Builder()
        configured = _SelfConfiguredBuilder()
        only_termination = with_rollout_settings(_Builder(), termination=CLAMP)
        default_strategy = MinViableGroup()
        default_termination = TerminationRewardPolicy(zero_reward_on_limit=True)
        dataset = with_default_rollout_settings(
            _ListDataset([[unset, configured, only_termination]]),
            strategy=default_strategy,
            termination=default_termination,
        )
        assert len(dataset) == 1
        filled, kept, half = dataset.get_batch(0)
        assert isinstance(filled, EnvGroupBuilder) and isinstance(half, EnvGroupBuilder)

        assert filled.rollout_strategy() is default_strategy
        assert filled.termination_policy() is default_termination
        assert kept is configured
        assert half.rollout_strategy() is default_strategy
        assert half.termination_policy() is CLAMP

    def test_explicit_fail_fast_on_a_builder_is_kept(self):
        fail_fast = with_rollout_settings(_Builder(), strategy=FailFast())
        dataset = with_default_rollout_settings(
            _ListDataset([[fail_fast]]), strategy=MinViableGroup()
        )
        assert dataset.get_batch(0)[0] is fail_fast


# ---------------------------------------------------------------------------
# Group-level error catching
# ---------------------------------------------------------------------------


def _filter_rollout(builder: EnvGroupBuilder, **kwargs: Any):
    return asyncio.run(
        do_group_rollout_and_filter_constant_reward(
            MagicMock(spec=tinker.SamplingClient),
            builder,
            max_tokens=8,
            temperature=1.0,
            do_remove_constant_reward_groups=False,
            **kwargs,
        )
    )


class TestCatchGroupErrors:
    def test_group_error_propagates_by_default(self):
        with (
            patch("tinker_cookbook.rl.rollouts.do_group_rollout", side_effect=RuntimeError("boom")),
            pytest.raises(RuntimeError, match="boom"),
        ):
            _filter_rollout(_Builder())

    def test_catch_group_errors_skips_the_group_without_warning(self):
        with (
            patch("tinker_cookbook.rl.rollouts.do_group_rollout", side_effect=RuntimeError("boom")),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error")
            assert _filter_rollout(_Builder(), catch_group_errors=True) is None

    def test_catch_group_errors_crosses_the_rollout_executor(self):
        """The flag travels with the task, and the worker reads the builder's own settings."""
        builder = with_rollout_settings(
            _Builder(grader_delay=0.2),
            strategy=_PrebuiltStrategy([_timed_out_trajectory(1.0)]),
            termination=TerminationRewardPolicy(grader_timeout_seconds=0.01),
        )
        with ThreadPoolExecutor(max_workers=1) as executor:
            set_rollout_executor(executor)
            try:
                assert _filter_rollout(builder, catch_group_errors=True) is None
                with pytest.raises(TimeoutError):
                    _filter_rollout(builder)
            finally:
                set_rollout_executor(None)


# ---------------------------------------------------------------------------
# Deprecated per-call overrides (removed in 0.9.0)
# ---------------------------------------------------------------------------


class TestDeprecatedOverrides:
    def test_do_group_rollout_strategy_and_termination_still_apply(self):
        builder = _Builder()
        strategy = _PrebuiltStrategy([_timed_out_trajectory(1.0)])
        with pytest.warns(DeprecationWarning, match=r"do_group_rollout\(strategy="):
            group = asyncio.run(
                do_group_rollout(builder, _Policy(), strategy=strategy, termination=CLAMP)
            )
        assert group.get_total_rewards() == [0.0]
        assert builder.events == ["grade", "cleanup"]

    def test_do_group_rollout_overrides_win_over_the_builders_own_settings(self):
        builder = _SelfConfiguredBuilder(num_failing=1)
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(RuntimeError, match="env step failed"),
        ):
            asyncio.run(do_group_rollout(builder, _Policy(), strategy=FailFast()))

    def test_filter_rollout_strategy_decides_group_error_catching(self):
        with patch(
            "tinker_cookbook.rl.rollouts.do_group_rollout", side_effect=RuntimeError("boom")
        ) as rollout:
            with pytest.warns(
                DeprecationWarning, match="do_group_rollout_and_filter_constant_reward"
            ):
                assert _filter_rollout(_Builder(), strategy=RetryOnFailure(max_retries=1)) is None
            wrapped = rollout.call_args.args[0]
            assert wrapped.rollout_strategy() == RetryOnFailure(max_retries=1)

            with pytest.warns(DeprecationWarning), pytest.raises(RuntimeError, match="boom"):
                _filter_rollout(_Builder(), strategy=FailFast())

    def test_evaluator_strategy_still_applies(self):
        builders: list[EnvGroupBuilder] = [_Builder(num_failing=1), _Builder()]
        with pytest.warns(DeprecationWarning, match=r"RLTestSetEvaluator\(strategy="):
            evaluator = RLTestSetEvaluator(
                _ListDataset([builders]),
                max_tokens=8,
                strategy=MinViableGroup(min_successful=1, max_retries=0),
            )
        assert evaluator.catch_group_errors is True
        metrics = asyncio.run(evaluator.eval_token_completer(_Policy()))
        assert metrics["test/rollout_errors/RuntimeError"] == 1.0

    def test_evaluator_catch_group_errors_without_strategy(self):
        builders: list[EnvGroupBuilder] = [_Builder(num_failing=1), _Builder()]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            evaluator = RLTestSetEvaluator(
                _ListDataset([builders]), max_tokens=8, catch_group_errors=True
            )
            metrics = asyncio.run(evaluator.eval_token_completer(_Policy()))
        assert metrics["test/rollout_errors/groups_skipped"] == 1.0

        failing = RLTestSetEvaluator(_ListDataset([builders]), max_tokens=8)
        with pytest.raises(RuntimeError, match="env step failed"):
            asyncio.run(failing.eval_token_completer(_Policy()))


# ---------------------------------------------------------------------------
# rl.train.main(): model defaults and the error counter
# ---------------------------------------------------------------------------

_MAIN_DATASETS: dict[str, tuple[RLDataset, RLDataset | None]] = {}


@chz.chz
class _PrebuiltDatasetBuilder(RLDatasetBuilder):
    key: str

    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        return _MAIN_DATASETS[self.key]


class _PastSetup(Exception):
    pass


def _run_main_until_the_training_loop(
    monkeypatch: pytest.MonkeyPatch, model_name: str, **config_kwargs: Any
) -> tuple[dict[str, Any], _Builder, EnvGroupBuilder]:
    """Run ``main()`` with fakes up to the training loop call and return the
    arguments it would have trained with, plus the two builders in the dataset:
    one that sets nothing and one that sets FailFast itself."""
    unset = _Builder()
    fail_fast = with_rollout_settings(_Builder(), strategy=FailFast())
    _MAIN_DATASETS["main"] = (_ListDataset([[unset, fail_fast]]), _ListDataset([[unset]]))
    recorded: dict[str, Any] = {}

    class _ServiceClient:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __enter__(self) -> _ServiceClient:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        async def create_lora_training_client(self, *args: Any, **kwargs: Any) -> object:
            return object()

    async def record_training_call(**kwargs: Any) -> None:
        recorded.update(kwargs)
        raise _PastSetup

    monkeypatch.setattr(
        train.ml_log,
        "setup_logging",
        lambda **kwargs: SimpleNamespace(store=None, get_logger_url=lambda: None),
    )
    monkeypatch.setattr(train, "fetch_model_pricing", lambda model_name: None)
    monkeypatch.setattr(train.checkpoint_utils, "get_last_checkpoint", lambda log_path: None)
    monkeypatch.setattr(train.checkpoint_utils, "CheckpointManager", lambda **kwargs: object())
    monkeypatch.setattr(train.tinker, "ServiceClient", _ServiceClient)
    monkeypatch.setattr(
        train.model_info, "warn_if_renderer_not_recommended", lambda model_name, renderer_name: None
    )
    monkeypatch.setattr(train, "get_tokenizer", lambda model_name: object())
    monkeypatch.setattr(train, "do_sync_training", record_training_call)

    config = train.Config(
        learning_rate=1e-5,
        dataset_builder=_PrebuiltDatasetBuilder(key="main"),
        model_name=model_name,
        recipe_name="rollout_settings_test",
        max_tokens=4,
        log_path="/unused",
        **config_kwargs,
    )
    with pytest.raises(_PastSetup):
        asyncio.run(train.main(config))
    return recorded, unset, fail_fast


class TestTrainMainSeam:
    def test_other_models_leave_builders_alone_and_still_count_errors(self, monkeypatch):
        recorded, unset, fail_fast = _run_main_until_the_training_loop(
            monkeypatch, "Qwen/Qwen3.5-9B"
        )
        assert recorded["catch_group_errors"] is False
        # Errors a builder's own strategy absorbs are reported even though
        # group-level errors are not caught.
        assert isinstance(recorded["error_counter"], RolloutErrorCounter)
        assert list(recorded["dataset"].get_batch(0)) == [unset, fail_fast]
        (evaluator,) = recorded["evaluators"]
        assert evaluator.catch_group_errors is False
        assert evaluator.rollout_loops_P == [unset]

    def test_inkling_models_fill_in_unset_builders_only(self, monkeypatch):
        recorded, unset, fail_fast = _run_main_until_the_training_loop(
            monkeypatch, "thinkingmachines/Inkling"
        )
        assert recorded["catch_group_errors"] is True
        assert isinstance(recorded["error_counter"], RolloutErrorCounter)
        filled, kept = recorded["dataset"].get_batch(0)
        assert isinstance(filled.rollout_strategy(), MinViableGroup)
        assert filled.termination_policy() == agentic().termination
        assert filled.task_id == unset.task_id
        # An explicit FailFast opts out of MinViableGroup; only the termination
        # policy it left unset is filled in.
        assert kept.rollout_strategy() == FailFast()
        assert kept.termination_policy() == agentic().termination
        # Evaluation gets the default strategy but, as before, no termination policy.
        (evaluator,) = recorded["evaluators"]
        assert evaluator.catch_group_errors is True
        (eval_builder,) = evaluator.rollout_loops_P
        assert isinstance(eval_builder.rollout_strategy(), MinViableGroup)
        assert eval_builder.termination_policy() is None

    def test_deprecated_config_fields_still_set_the_defaults(self, monkeypatch):
        strategy = RetryOnFailure(max_retries=5)
        with pytest.warns(DeprecationWarning) as caught:
            recorded, _, _ = _run_main_until_the_training_loop(
                monkeypatch, "Qwen/Qwen3.5-9B", rollout_error_tolerance=strategy, termination=CLAMP
            )
        assert [str(w.message).split("'")[1] for w in caught] == [
            "Config.rollout_error_tolerance",
            "Config.termination",
        ]
        assert recorded["catch_group_errors"] is True
        filled, kept = recorded["dataset"].get_batch(0)
        assert filled.rollout_strategy() == strategy
        assert filled.termination_policy() == CLAMP
        assert kept.rollout_strategy() == FailFast()
