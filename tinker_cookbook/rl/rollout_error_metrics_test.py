"""Tests that the training loops report ``rollout_errors/*`` metrics correctly.

The loops get a :class:`RolloutErrorCounter` whether or not group-level errors
are caught, so errors that a builder's own rollout strategy absorbs are
reported, and a group dropped by the constant-reward filter is not counted as
skipped for a rollout error.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import Any, cast

import pytest
import tinker

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.rl.async_training_test import (
    _FakeTokenizer,
    _FakeTrainingClient,
    _Harness,
    _ListDataset,
    _SleepEnv,
    _SleepEnvGroupBuilder,
    _UnusedDatasetBuilder,
)
from tinker_cookbook.rl.rollout_strategy import MinViableGroup, RetryOnFailure, RolloutStrategy
from tinker_cookbook.rl.rollouts import RolloutErrorCounter
from tinker_cookbook.rl.train import (
    AsyncConfig,
    Config,
    StreamMinibatchConfig,
    do_async_training,
    do_sync_training,
    do_sync_training_with_stream_minibatch,
)
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, RolloutLoop
from tinker_cookbook.utils import ml_log

MODES = ["sync", "stream_minibatch", "async"]


class _FlakyEnvGroupBuilder(_SleepEnvGroupBuilder):
    """Three envs; the last one fails the first time the group is built.

    The builder carries its own rollout strategy, as a recipe's builder would.
    """

    def __init__(self, problem_id: int, harness: _Harness, strategy: RolloutStrategy):
        super().__init__(problem_id, latency_s=0.0, group_size=3, harness=harness)
        self._strategy = strategy
        self._times_built = 0

    def rollout_strategy(self) -> RolloutStrategy:
        return self._strategy

    async def make_envs(self) -> Sequence[Env]:
        self._times_built += 1
        envs = list(await super().make_envs())
        cast(_SleepEnv, envs[-1]).fail = self._times_built == 1
        return envs


async def _run_training_loop(
    mode: str,
    tmp_path: Any,
    harness: _Harness,
    rollout_loops: Sequence[RolloutLoop],
    *,
    remove_constant_reward_groups: bool = False,
) -> tuple[RolloutErrorCounter, list[dict[str, Any]]]:
    """Run one training loop over one batch, the way ``main()`` calls it for a
    model whose default leaves group-level errors uncaught."""
    training_client = _FakeTrainingClient(harness, train_time_s=0.001)
    config = Config(
        learning_rate=1e-5,
        dataset_builder=_UnusedDatasetBuilder(),
        model_name="fake-model",
        recipe_name="rollout_error_metrics_test",
        max_tokens=4,
        log_path=str(tmp_path),
        eval_every=0,
        save_every=0,
        num_groups_to_log=0,
        rollout_json_export=False,
        remove_constant_reward_groups=remove_constant_reward_groups,
        stream_minibatch_config=(
            StreamMinibatchConfig(groups_per_batch=len(rollout_loops), num_minibatches=1)
            if mode == "stream_minibatch"
            else None
        ),
        async_config=(
            AsyncConfig(
                groups_per_batch=len(rollout_loops),
                sampling_steps_ahead=0,
                inflight_weight_updates=False,
            )
            if mode == "async"
            else None
        ),
    )
    assert config.effective_catch_group_errors() is False
    loop_fn = {
        "sync": do_sync_training,
        "stream_minibatch": do_sync_training_with_stream_minibatch,
        "async": do_async_training,
    }[mode]
    error_counter = RolloutErrorCounter()
    ml_logger = ml_log.setup_logging(log_dir=str(tmp_path), do_configure_logging_module=False)
    try:
        checkpoint_mgr = checkpoint_utils.CheckpointManager(
            training_client=cast(tinker.TrainingClient, training_client),
            service_client=cast(tinker.ServiceClient, None),
            log_path=str(tmp_path),
            save_every=0,
            store=ml_logger.store,
        )
        await asyncio.wait_for(
            loop_fn(
                start_batch=0,
                end_batch=1,
                num_batches=1,
                config=config,
                training_client=cast(tinker.TrainingClient, training_client),
                kl_reference_client=None,
                evaluators=[],
                dataset=_ListDataset([list(rollout_loops)]),
                ml_logger=ml_logger,
                tokenizer=cast(Any, _FakeTokenizer()),
                error_counter=error_counter,
                catch_group_errors=False,
                checkpoint_mgr=checkpoint_mgr,
            ),
            timeout=30.0,
        )
    finally:
        ml_logger.close()
    with open(tmp_path / "metrics.jsonl") as f:
        rows = [json.loads(line) for line in f]
    return error_counter, rows


def _trained_problems(harness: _Harness) -> set[int]:
    return {problem_id for problem_id, _, _ in harness.trained_records}


def _rollout_error_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {k: v for row in rows for k, v in row.items() if k.startswith("rollout_errors/")}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "strategy",
    [RetryOnFailure(max_retries=2), MinViableGroup(min_successful=2, max_retries=0)],
    ids=["retry_on_failure", "min_viable_group"],
)
def test_errors_absorbed_by_a_builders_strategy_are_reported(tmp_path, mode, strategy):
    """The strategy comes from the builder and group errors are not caught (the
    default for models other than thinkingmachines/Inkling), yet the rollout
    error the strategy absorbed still reaches the logged metrics."""
    harness = _Harness()
    builders: list[EnvGroupBuilder] = [
        _FlakyEnvGroupBuilder(0, harness, strategy),
        _SleepEnvGroupBuilder(1, latency_s=0.0, group_size=2, harness=harness),
    ]
    counter, rows = asyncio.run(_run_training_loop(mode, tmp_path, harness, builders))

    expected = {
        "rollout_errors/RuntimeError": 1.0,
        "rollout_errors/total": 1.0,
        "rollout_errors/groups_skipped": 0.0,
    }
    assert counter.get_metrics() == expected
    assert _rollout_error_metrics(rows) == expected
    assert _trained_problems(harness) == {0, 1}


@pytest.mark.parametrize("mode", MODES)
def test_constant_reward_filter_is_not_counted_as_a_skipped_group(tmp_path, mode):
    harness = _Harness(filtered_problems={1})
    builders: list[EnvGroupBuilder] = [
        _SleepEnvGroupBuilder(0, latency_s=0.0, group_size=2, harness=harness),
        _SleepEnvGroupBuilder(
            1, latency_s=0.0, group_size=2, harness=harness, constant_reward=True
        ),
        _SleepEnvGroupBuilder(2, latency_s=0.0, group_size=2, harness=harness),
    ]
    counter, rows = asyncio.run(
        _run_training_loop(mode, tmp_path, harness, builders, remove_constant_reward_groups=True)
    )

    assert counter.get_metrics() == {}
    assert _rollout_error_metrics(rows) == {}
    assert _trained_problems(harness) == {0, 2}
