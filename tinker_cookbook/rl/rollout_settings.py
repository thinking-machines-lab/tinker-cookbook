"""Set a rollout strategy and termination policy on env group builders.

An :class:`~tinker_cookbook.rl.types.EnvGroupBuilder` owns how its group is
collected and graded through ``rollout_strategy()`` and
``termination_policy()``.  Subclasses override those methods; the helpers here
set them without subclassing:

- :func:`with_rollout_settings` sets them on one builder.
- :func:`with_default_rollout_settings` fills them in for every builder of a
  dataset that leaves them unset.

Both settings belong to :class:`~tinker_cookbook.rl.types.EnvGroupBuilder`.  A
:class:`~tinker_cookbook.rl.types.RolloutLoop` that is not one owns its
retries and grading, and is never wrapped.
"""

import copy
from collections.abc import Sequence
from typing import Any

from tinker_cookbook.rl.rollout_limits import TerminationRewardPolicy
from tinker_cookbook.rl.rollout_strategy import RolloutStrategy
from tinker_cookbook.rl.types import (
    Env,
    EnvGroupBuilder,
    Metrics,
    RLDataset,
    RolloutLoop,
    Trajectory,
)


class _EnvGroupBuilderWithRolloutSettings(EnvGroupBuilder):
    """Delegates to ``builder``, overriding the rollout settings that are not ``None``."""

    def __init__(
        self,
        builder: EnvGroupBuilder,
        strategy: RolloutStrategy | None,
        termination: TerminationRewardPolicy | None,
    ):
        self._builder = builder
        self._strategy = strategy
        self._termination = termination

    async def make_envs(self) -> Sequence[Env]:
        return await self._builder.make_envs()

    async def compute_group_rewards(
        self, trajectory_group: list[Trajectory], env_group: Sequence[Env]
    ) -> list[tuple[float, Metrics]]:
        return await self._builder.compute_group_rewards(trajectory_group, env_group)

    def rollout_strategy(self) -> RolloutStrategy | None:
        if self._strategy is not None:
            return self._strategy
        return self._builder.rollout_strategy()

    def termination_policy(self) -> TerminationRewardPolicy | None:
        if self._termination is not None:
            return self._termination
        return self._builder.termination_policy()

    async def cleanup(self) -> None:
        await self._builder.cleanup()

    def logging_tags(self) -> list[str]:
        return self._builder.logging_tags()

    def __copy__(self) -> "_EnvGroupBuilderWithRolloutSettings":
        # RLTestSetEvaluator shallow-copies builders so that overlapping
        # evaluations keep separate per-rollout state. That state lives on the
        # wrapped builder, so it is the one that has to be copied.
        return type(self)(copy.copy(self._builder), self._strategy, self._termination)

    def __getattr__(self, name: str) -> Any:
        # Reached only for names this class lacks, so code that reads fields
        # or calls methods of the wrapped builder keeps working. Dunder
        # lookups, which pickle makes before ``_builder`` is restored, are not
        # forwarded.
        if name.startswith("__") or name == "_builder":
            raise AttributeError(name)
        return getattr(self._builder, name)


def with_rollout_settings(
    env_group_builder: EnvGroupBuilder,
    *,
    strategy: RolloutStrategy | None = None,
    termination: TerminationRewardPolicy | None = None,
) -> EnvGroupBuilder:
    """Return a builder that runs ``env_group_builder`` with the given rollout settings.

    Use this to attach a rollout strategy or termination policy to an existing
    builder without subclassing it.  The result is pickleable whenever
    ``env_group_builder`` is, delegates ``make_envs()``,
    ``compute_group_rewards()``, ``cleanup()``, and ``logging_tags()``, and
    forwards other attribute reads to ``env_group_builder``.

    Args:
        env_group_builder (EnvGroupBuilder): The builder to run.
        strategy (RolloutStrategy | None): Returned by ``rollout_strategy()``.
            ``None`` keeps what ``env_group_builder.rollout_strategy()``
            returns.
        termination (TerminationRewardPolicy | None): Returned by
            ``termination_policy()``.  ``None`` keeps what
            ``env_group_builder.termination_policy()`` returns.

    Returns:
        EnvGroupBuilder: A builder with the given settings.

    Example::

        builder = with_rollout_settings(
            builder,
            strategy=RetryOnFailure(max_retries=3),
            termination=agentic().termination,
        )
    """
    return _EnvGroupBuilderWithRolloutSettings(env_group_builder, strategy, termination)


class _DefaultRolloutSettingsDataset(RLDataset):
    """Fills the rollout settings that the wrapped dataset's env group builders leave unset."""

    def __init__(
        self,
        dataset: RLDataset,
        strategy: RolloutStrategy | None,
        termination: TerminationRewardPolicy | None,
    ):
        self._dataset = dataset
        self._strategy = strategy
        self._termination = termination

    def get_batch(self, index: int) -> Sequence[RolloutLoop]:
        return [
            self._with_defaults(rollout_loop)
            if isinstance(rollout_loop, EnvGroupBuilder)
            else rollout_loop
            for rollout_loop in self._dataset.get_batch(index)
        ]

    def __len__(self) -> int:
        return len(self._dataset)

    def _with_defaults(self, builder: EnvGroupBuilder) -> EnvGroupBuilder:
        strategy = self._strategy if builder.rollout_strategy() is None else None
        termination = self._termination if builder.termination_policy() is None else None
        if strategy is None and termination is None:
            return builder
        return with_rollout_settings(builder, strategy=strategy, termination=termination)


def with_default_rollout_settings(
    dataset: RLDataset,
    *,
    strategy: RolloutStrategy | None = None,
    termination: TerminationRewardPolicy | None = None,
) -> RLDataset:
    """Return a dataset whose builders fall back to the given rollout settings.

    A builder keeps every setting it defines itself (a non-``None``
    ``rollout_strategy()`` or ``termination_policy()``); only the settings it
    leaves unset are filled in.  Rollout loops that are not an
    :class:`~tinker_cookbook.rl.types.EnvGroupBuilder` are passed through
    untouched.  The RL training loop uses this to apply a model's default
    strategy and termination policy.

    Args:
        dataset (RLDataset): The dataset to read batches from.
        strategy (RolloutStrategy | None): Strategy for builders whose
            ``rollout_strategy()`` returns ``None``.  An explicit strategy,
            including ``FailFast()``, is recorded on those builders, so a
            later ``with_default_rollout_settings`` around the result leaves
            them alone.
        termination (TerminationRewardPolicy | None): Policy for builders
            whose ``termination_policy()`` returns ``None``.

    Returns:
        RLDataset: ``dataset`` itself when there is nothing to fill in,
            otherwise a dataset that wraps its builders as needed.
    """
    if strategy is None and termination is None:
        return dataset
    return _DefaultRolloutSettingsDataset(dataset, strategy, termination)
