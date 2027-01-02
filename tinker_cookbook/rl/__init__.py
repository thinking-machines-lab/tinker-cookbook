"""Reinforcement learning: environment protocol, types, and training loops."""

from tinker_cookbook.rl.dataset_utils import (
    EpochCycledRLDataset,
    cycle_permutation,
    epoch_batch_index,
)
from tinker_cookbook.rl.interleaved import InterleavedRLDatasetBuilder
from tinker_cookbook.rl.rollout_settings import (
    with_default_rollout_settings,
    with_rollout_settings,
)
from tinker_cookbook.rl.rollout_strategy import FailFast, RetryOnFailure, RolloutStrategy
from tinker_cookbook.rl.triage import (
    TriageConfig,
    aggregate_triage_metrics,
    compute_triage_gate_weights,
    compute_triage_loss,
    compute_triage_repair_penalty,
    count_triage_segments,
    make_triage_loss_fn,
    validate_triage_loss_config,
)
from tinker_cookbook.rl.types import (
    Action,
    ActionExtra,
    Env,
    EnvGroupBuilder,
    Logs,
    Metrics,
    Observation,
    RLDataset,
    RLDatasetBuilder,
    RolloutError,
    RolloutLoop,
    StepResult,
    Trajectory,
    TrajectoryGroup,
    Transition,
)

__all__ = [
    # Core protocol and types (types.py)
    "Action",
    "ActionExtra",
    "Env",
    "EnvGroupBuilder",
    "RolloutLoop",
    "Logs",
    "Metrics",
    "Observation",
    "RLDataset",
    "RLDatasetBuilder",
    "RolloutError",
    "StepResult",
    "Trajectory",
    "TrajectoryGroup",
    "Transition",
    # Dataset utilities (dataset_utils.py)
    "EpochCycledRLDataset",
    "cycle_permutation",
    "epoch_batch_index",
    # Interleaved datasets (interleaved.py)
    "InterleavedRLDatasetBuilder",
    # Rollout strategies (rollout_strategy.py)
    "FailFast",
    "RetryOnFailure",
    "RolloutStrategy",
    # Rollout settings on env group builders (rollout_settings.py)
    "with_default_rollout_settings",
    "with_rollout_settings",
    # Direction-aware training-inference mismatch stabilization (triage.py)
    "TriageConfig",
    "aggregate_triage_metrics",
    "compute_triage_gate_weights",
    "compute_triage_loss",
    "compute_triage_repair_penalty",
    "count_triage_segments",
    "make_triage_loss_fn",
    "validate_triage_loss_config",
]
