"""Utilities for exporting per-rollout records to JSONL."""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker

from tinker_cookbook.rl.types import TrajectoryGroup
from tinker_cookbook.utils.deprecation import deprecated
from tinker_cookbook.utils.misc_utils import safezip

logger = logging.getLogger(__name__)

_JSON_PRIMITIVE_TYPES = frozenset((float, int, str, bool, type(None)))
_JSON_SEQUENCE_TYPES = frozenset((list, tuple))
_ModelInput = tinker.ModelInput
_EncodedTextChunk = tinker.EncodedTextChunk


@dataclass(frozen=True)
class RolloutSummaryExportConfig:
    """Metadata for one rollout-summary JSONL export.

    Attributes:
        split: Dataset split name (e.g. ``"train"``, ``"eval/gsm8k"``).
        iteration: Training iteration / batch index.
        base_name: Prefix for the JSONL file (e.g. ``"train"``, ``"eval_gsm8k"``).
            Used by ``TrainingRunStore.write_rollouts()``.
        sampling_client_step: Step counter of the sampling client
            used to generate the rollouts, or ``None`` if not applicable.
    """

    split: str
    iteration: int
    base_name: str
    sampling_client_step: int | None = None


@dataclass(frozen=True)
class RolloutSummaryGroup:
    """One group of trajectories to serialize into rollout-summary JSONL records.

    Bundles a :class:`TrajectoryGroup` with its logging tags and the optional
    sampling-client step so that serialization helpers can iterate over a flat
    sequence of these objects.

    Attributes:
        trajectory_group (TrajectoryGroup): The trajectory group to serialize.
        tags (list[str]): Logging / categorization tags (e.g. environment name).
        sampling_client_step (int | None): Step counter of the sampling client,
            or ``None`` if not tracked.
    """

    trajectory_group: TrajectoryGroup
    tags: list[str]
    sampling_client_step: int | None = None


def _json_safe_fallback(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            logger.debug("Failed to convert %r via .item(), falling back to str()", type(value))
    return str(value)


def _json_safe_dict(value: dict[Any, Any]) -> dict[str, Any]:
    if type(value) is dict:
        if not value:
            return {}
        out = value.copy()
        has_non_str_key = False
        for k, v in value.items():
            if type(k) is str:
                if type(v) not in _JSON_PRIMITIVE_TYPES:
                    out[k] = _json_safe(v)
            else:
                has_non_str_key = True
                del out[k]
                out[str(k)] = v if type(v) in _JSON_PRIMITIVE_TYPES else _json_safe(v)
        if has_non_str_key:
            return {str(k): _json_safe(v) for k, v in value.items()}
        return out
    return {str(k): _json_safe(v) for k, v in value.items()}


def _json_safe(value: Any) -> Any:
    """Convert values to JSON-serializable form."""
    t = type(value)
    if t in _JSON_PRIMITIVE_TYPES:
        return value
    if t is dict:
        if not value:
            return {}
        out = value.copy()
        has_non_str_key = False
        for k, v in value.items():
            if type(k) is str:
                if type(v) not in _JSON_PRIMITIVE_TYPES:
                    out[k] = _json_safe(v)
            else:
                has_non_str_key = True
                del out[k]
                out[str(k)] = v if type(v) in _JSON_PRIMITIVE_TYPES else _json_safe(v)
        if has_non_str_key:
            return {str(k): _json_safe(v) for k, v in value.items()}
        return out
    if t in _JSON_SEQUENCE_TYPES:
        if not value:
            return []
        return [v if type(v) in _JSON_PRIMITIVE_TYPES else _json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return _json_safe_fallback(value)


def _model_input_length(ob: Any) -> int:
    if type(ob) is _ModelInput:
        chunks = ob.chunks
        n_chunks = len(chunks)
        if n_chunks == 1:
            c0 = chunks[0]
            if type(c0) is _EncodedTextChunk:
                return len(c0.tokens)
        elif n_chunks == 0:
            return 0
    return int(ob.length)


def serialize_rollout_summaries(
    *,
    split: str,
    iteration: int,
    trajectory_groups_P: Sequence[TrajectoryGroup],
    taglist_P: Sequence[list[str]],
    sampling_client_steps_P: Sequence[int | None] | None = None,
) -> list[dict[str, Any]]:
    """Serialize trajectory groups into JSON-safe rollout summary records.

    Returns one record per trajectory, suitable for writing to JSONL via
    ``TrainingRunStore.write_rollouts()`` or ``write_rollout_summaries_jsonl()``.

    Each record contains::

        {
            "schema_version": 1,
            "split": str, "iteration": int, "group_idx": int, "traj_idx": int,
            "tags": list[str], "sampling_client_step": int | None,
            "total_reward": float, "final_reward": float,
            "trajectory_metrics": dict, "final_ob_len": int,
            "steps": [{"step_idx", "ob_len", "ac_len", "reward", "episode_done", "metrics", "logs"}, ...]
        }

    Args:
        split: Dataset split identifier (e.g. ``"train"``, ``"test"``).
        iteration: Training iteration / batch index.
        trajectory_groups_P: One trajectory group per problem (subscript ``_P``).
        taglist_P: Tags for each trajectory group, aligned with *trajectory_groups_P*.
        sampling_client_steps_P: Per-group sampling-client step counters, or ``None``.

    Returns:
        List of JSON-serializable rollout summary records, one per trajectory.
    """
    records: list[dict[str, Any]] = []
    prims = _JSON_PRIMITIVE_TYPES
    safe = _json_safe
    safe_dict = _json_safe_dict
    ob_len = _model_input_length

    for group_idx, (trajectory_group, tags) in enumerate(safezip(trajectory_groups_P, taglist_P)):
        total_rewards_G = trajectory_group.get_total_rewards()
        final_rewards_G = trajectory_group.final_rewards_G
        metrics_G = trajectory_group.metrics_G
        sampling_step = (
            sampling_client_steps_P[group_idx] if sampling_client_steps_P is not None else None
        )
        if sampling_step is not None and type(sampling_step) not in prims:
            sampling_step = safe(sampling_step)
        group_tags = [t if type(t) is str else safe(t) for t in tags]

        for traj_idx, trajectory in enumerate(trajectory_group.trajectories_G):
            steps = [
                {
                    "step_idx": step_idx,
                    "ob_len": ob_len(transition.ob),
                    "ac_len": len(transition.ac.tokens),
                    "reward": transition.reward
                    if type(transition.reward) in prims
                    else safe(transition.reward),
                    "episode_done": transition.episode_done,
                    "metrics": safe_dict(transition.metrics),
                    "logs": safe_dict(transition.logs),
                }
                for step_idx, transition in enumerate(trajectory.transitions)
            ]
            total_reward = total_rewards_G[traj_idx]
            final_reward = final_rewards_G[traj_idx]
            records.append(
                {
                    "schema_version": 1,
                    "split": split,
                    "iteration": iteration,
                    "group_idx": group_idx,
                    "traj_idx": traj_idx,
                    "tags": group_tags.copy(),
                    "sampling_client_step": sampling_step,
                    "total_reward": total_reward
                    if type(total_reward) in prims
                    else safe(total_reward),
                    "final_reward": final_reward
                    if type(final_reward) in prims
                    else safe(final_reward),
                    "trajectory_metrics": safe_dict(metrics_G[traj_idx]),
                    "steps": steps,
                    "final_ob_len": ob_len(trajectory.final_ob),
                }
            )
    return records


@deprecated(
    message="Use serialize_rollout_summaries() + store.write_rollouts() instead.",
    removal_version="0.4.0",
)
def write_rollout_summaries_jsonl(
    path: str | Path,
    *,
    split: str,
    iteration: int,
    trajectory_groups_P: Sequence[TrajectoryGroup],
    taglist_P: Sequence[list[str]],
    sampling_client_steps_P: Sequence[int | None] | None = None,
) -> None:
    """Write one JSON record per rollout trajectory to a JSONL file.

    .. deprecated::
        Prefer ``serialize_rollout_summaries()`` + ``store.write_rollouts()``.

    Args:
        path (str | Path): Destination file path.
        split (str): Dataset split identifier.
        iteration (int): Training iteration / batch index.
        trajectory_groups_P (Sequence[TrajectoryGroup]): One trajectory group per problem.
        taglist_P (Sequence[list[str]]): Tags for each trajectory group.
        sampling_client_steps_P (Sequence[int | None] | None): Per-group step counters.
    """
    records = serialize_rollout_summaries(
        split=split,
        iteration=iteration,
        trajectory_groups_P=trajectory_groups_P,
        taglist_P=taglist_P,
        sampling_client_steps_P=sampling_client_steps_P,
    )
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with open(path_obj, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def rollout_summaries_jsonl_path(iteration_dir: Path, base_name: str) -> Path:
    """Build the rollout-summary JSONL path inside an iteration subdirectory.

    Args:
        iteration_dir (Path): Directory for the current training iteration.
        base_name (str): Prefix used to distinguish different summary files
            (e.g. ``"train"`` or ``"test"``).

    Returns:
        Path: The constructed path, e.g.
            ``iteration_dir / "train_rollout_summaries.jsonl"``.
    """
    return iteration_dir / f"{base_name}_rollout_summaries.jsonl"


def serialize_rollout_summaries_from_groups(
    *,
    split: str,
    iteration: int,
    groups_P: Sequence[RolloutSummaryGroup],
) -> list[dict[str, Any]]:
    """Serialize pre-grouped rollout summaries into JSON-safe dicts.

    Convenience wrapper around :func:`serialize_rollout_summaries` that accepts
    :class:`RolloutSummaryGroup` objects.
    """
    return serialize_rollout_summaries(
        split=split,
        iteration=iteration,
        trajectory_groups_P=[group.trajectory_group for group in groups_P],
        taglist_P=[group.tags for group in groups_P],
        sampling_client_steps_P=[group.sampling_client_step for group in groups_P],
    )


def write_rollout_summaries_jsonl_from_groups(
    path: Path,
    *,
    split: str,
    iteration: int,
    groups_P: Sequence[RolloutSummaryGroup],
) -> None:
    """Serialize rollout summaries from pre-grouped records to a JSONL file.

    A convenience wrapper around :func:`write_rollout_summaries_jsonl` that
    accepts a sequence of :class:`RolloutSummaryGroup` objects instead of
    parallel sequences of trajectory groups, tags, and sampling steps.

    Args:
        path (Path): Destination file path.
        split (str): Dataset split identifier (e.g. ``"train"``).
        iteration (int): Training iteration / batch index.
        groups_P (Sequence[RolloutSummaryGroup]): One summary group per
            problem, each containing a trajectory group, tags, and an optional
            sampling-client step.
    """
    write_rollout_summaries_jsonl(
        path,
        split=split,
        iteration=iteration,
        trajectory_groups_P=[group.trajectory_group for group in groups_P],
        taglist_P=[group.tags for group in groups_P],
        sampling_client_steps_P=[group.sampling_client_step for group in groups_P],
    )
