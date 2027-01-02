"""TRIAGE for learner-sampler log-probability mismatch (https://arxiv.org/abs/2610.07043).

Gate redistributes policy gradient weight within a response. Repair penalizes
negative mean gaps in positive-advantage segments. Both use learner minus sampler
log probabilities and count positions from the first active token of each datum.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Self, cast, overload

import chz
import tinker
import torch
from tinker.types import LossFnType
from torch.autograd.graph import register_multi_grad_hook

from tinker_cookbook.exceptions import ConfigurationError

if TYPE_CHECKING:
    # safezip is zip(strict=True). Keep zip's per-argument overloads for ragged batches.
    from builtins import zip as safezip
else:
    from tinker_cookbook.utils.misc_utils import safezip

Responses = torch.Tensor | Sequence[torch.Tensor]
TRIAGE_SUPPORTED_LOSS_FNS: frozenset[LossFnType] = frozenset({"ppo", "importance_sampling"})
DEFAULT_PPO_CLIP_LOW_THRESHOLD: float = 0.8
DEFAULT_PPO_CLIP_HIGH_THRESHOLD: float = 1.2


def _positive_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= 2**63 - 1:
        raise ConfigurationError(f"{name} must be a positive int64.")


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigurationError(f"{name} must be a finite real number.")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ConfigurationError(f"{name} is too large to represent.") from exc
    fp32 = torch.finfo(torch.float32)
    if not math.isfinite(number) or abs(number) > fp32.max:
        raise ConfigurationError(f"{name} must be finite in fp32.")
    if number and abs(number) < fp32.tiny * fp32.eps:
        raise ConfigurationError(f"{name} is too small to represent in fp32.")
    return number


@chz.chz
class TriageConfig:
    """TRIAGE Gate and Repair parameters. A zero repair_coef enables Gate alone."""

    gate_segment_size: int = 64
    gate_mean_gap_threshold: float = -0.15
    gate_mean_gap_weight: float = 0.3
    gate_severe_gap_threshold: float = -0.45
    gate_severe_weight: float = 0.1
    gate_tail_gap_threshold: float = -1.5
    gate_tail_count: int = 2
    repair_segment_size: int = 128
    repair_gap_threshold: float = -0.03
    repair_huber_beta: float = 0.022360679775
    repair_coef: float = 0.015

    @classmethod
    def _validate_numbers(cls, data: Mapping[str, object]) -> None:
        fields = chz.chz_fields(cls)
        for name, value in data.items():
            if name not in fields:
                raise ConfigurationError(f"Unknown TRIAGE parameter: {name!r}")
            field = fields[name]
            if field.final_type is int:
                _positive_int(name, value)
            else:
                _finite(name, value)

    @chz.validate
    def _validate(self) -> None:
        self._validate_numbers(self.to_dict())
        if not self.gate_severe_gap_threshold <= self.gate_mean_gap_threshold <= 0:
            raise ConfigurationError(
                "Expected gate_severe_gap_threshold <= gate_mean_gap_threshold <= 0."
            )
        if self.gate_tail_gap_threshold > 0:
            raise ConfigurationError("gate_tail_gap_threshold must be nonpositive.")
        if not 1e-8 <= self.gate_severe_weight <= self.gate_mean_gap_weight <= 1:
            raise ConfigurationError(
                "Expected 1e-8 <= gate_severe_weight <= gate_mean_gap_weight <= 1."
            )
        if self.repair_gap_threshold > 0:
            raise ConfigurationError("repair_gap_threshold must be nonpositive.")
        if self.repair_huber_beta <= 0:
            raise ConfigurationError("repair_huber_beta must be positive.")
        if self.repair_coef < 0:
            raise ConfigurationError("repair_coef must be nonnegative.")

    def to_dict(self) -> dict[str, int | float]:
        return chz.asdict(self)

    @classmethod
    def from_dict(cls, data: object) -> Self:
        # Reject non-numeric inputs before Blueprint can interpret them as CLI values.
        if not isinstance(data, Mapping):
            raise ConfigurationError("TRIAGE parameters must be a mapping.")
        options = dict(cast(Mapping[str, object], data))
        cls._validate_numbers(options)
        return chz.Blueprint(cls).apply(options).make()


def validate_triage_loss_config(
    loss_fn: LossFnType, loss_fn_config: Mapping[str, object] | None = None
) -> tuple[float, float]:
    """Validate the local policy objective and resolve PPO clipping bounds."""
    if loss_fn not in TRIAGE_SUPPORTED_LOSS_FNS:
        raise ConfigurationError(
            "TRIAGE runs via forward_backward_custom and supports loss_fn='ppo' (recommended) "
            f"or loss_fn='importance_sampling'. Server-side loss {loss_fn!r} is unsupported."
        )
    if loss_fn == "importance_sampling" and loss_fn_config:
        raise ConfigurationError("TRIAGE importance_sampling takes no loss_fn_config parameters.")
    options = loss_fn_config or {}
    unknown = options.keys() - {"clip_low_threshold", "clip_high_threshold"}
    if unknown:
        raise ConfigurationError(f"Unknown TRIAGE PPO loss_fn_config keys: {unknown}")
    low = _finite(
        "clip_low_threshold", options.get("clip_low_threshold", DEFAULT_PPO_CLIP_LOW_THRESHOLD)
    )
    high = _finite(
        "clip_high_threshold", options.get("clip_high_threshold", DEFAULT_PPO_CLIP_HIGH_THRESHOLD)
    )
    if not 0.0 < low <= 1.0 <= high:
        raise ConfigurationError("Expected 0 < clip_low_threshold <= 1 <= clip_high_threshold.")
    return low, high


def _row_length(row: object) -> int:
    if not isinstance(row, torch.Tensor) or row.ndim != 1:
        raise ValueError("Expected a packed sequence of 1D tensors.")
    return row.numel()


def _flatten(values: Responses) -> tuple[torch.Tensor, list[int]]:
    if isinstance(values, torch.Tensor):
        if values.ndim != 2:
            raise ValueError("Expected a padded [batch, tokens] tensor.")
        return values.flatten(), [values.size(1)] * values.size(0)
    lengths = [_row_length(row) for row in values]
    return (torch.cat(list(values)) if values else torch.empty(0)), lengths


class _Segments:
    """Index a flat token buffer without padding ragged rows to the longest response."""

    def __init__(self, response_mask: Responses, segment_size: int):
        mask, self.lengths = _flatten(response_mask)
        self.active = mask > 0
        sizes = [(length + segment_size - 1) // segment_size for length in self.lengths]
        self.size = sum(sizes)
        lengths, counts = torch.tensor([self.lengths, sizes], dtype=torch.long, device=mask.device)
        offsets = counts.cumsum(0) - counts
        self.rows = torch.repeat_interleave(lengths, output_size=mask.numel())

        # Only the leading padding shifts the origin. Observations and masked
        # turns inside a response still occupy positions in the segment grid.
        positions = torch.arange(mask.numel(), device=mask.device)
        first = positions.new_full((len(self.lengths),), mask.numel())
        first.scatter_reduce_(
            0, self.rows, torch.where(self.active, positions, mask.numel()), reduce="amin"
        )
        self.ids = offsets[self.rows] + (positions - first[self.rows]).clamp_min(0) // segment_size

    def segment_sum(self, values: torch.Tensor) -> torch.Tensor:
        return values.new_zeros(self.size).scatter_add_(0, self.ids, values)

    def response_sum(self, values: torch.Tensor) -> torch.Tensor:
        # A single fp32 scatter accumulator loses mass over long responses.
        if not self.lengths:
            return values.new_empty(0)
        return torch.stack([row.sum() for row in values.split_with_sizes(self.lengths)])


def count_triage_segments(response_mask: Responses, segment_size: int) -> torch.Tensor:
    """Count segments containing at least one active token across all responses."""
    _positive_int("segment_size", segment_size)
    segments = _Segments(response_mask, segment_size)
    return (segments.segment_sum(segments.active.long()) > 0).sum()


def _compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _segment_stats(
    delta: Responses, advantages: Responses, response_mask: Responses, segment_size: int
) -> tuple[_Segments, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    for values in (advantages, response_mask):
        if isinstance(delta, torch.Tensor) != isinstance(values, torch.Tensor):
            raise ValueError("TRIAGE inputs must all be padded or all be packed.")
        if (
            isinstance(delta, torch.Tensor)
            and isinstance(values, torch.Tensor)
            and delta.shape != values.shape
        ):
            raise ValueError("TRIAGE inputs must have matching shapes.")
    segments = _Segments(response_mask, segment_size)
    gap, lengths = _flatten(delta)
    advantage, adv_lengths = _flatten(advantages)
    if lengths != segments.lengths or lengths != adv_lengths:
        raise ValueError("TRIAGE inputs must have matching batch lengths and token shapes.")

    active = segments.active
    dtype = _compute_dtype(gap)
    if gap.numel() == 0:
        # Keep all empty differentiable inputs connected even without a segment.
        gap = gap.to(dtype) + advantage.to(dtype) + _flatten(response_mask)[0].to(dtype)
    gap = torch.where(active, gap.to(dtype), 0.0)
    advantage = torch.where(active, advantage.detach().to(dtype), 0.0)
    counts = segments.segment_sum(active.to(dtype))
    mean_gap = segments.segment_sum(gap) / counts.clamp_min(1)
    return segments, gap, mean_gap, segments.segment_sum(advantage), counts


@overload
def compute_triage_gate_weights(
    delta: torch.Tensor, advantages: torch.Tensor, response_mask: torch.Tensor, config: TriageConfig
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def compute_triage_gate_weights(
    delta: Sequence[torch.Tensor],
    advantages: Sequence[torch.Tensor],
    response_mask: Sequence[torch.Tensor],
    config: TriageConfig,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]: ...


@torch.no_grad()
def compute_triage_gate_weights(
    delta: Responses, advantages: Responses, response_mask: Responses, config: TriageConfig
) -> tuple[torch.Tensor, torch.Tensor] | tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Return normalized weights and the tokens gated before normalization."""
    segments, gap, mean_gap, advantage_sum, _ = _segment_stats(
        delta, advantages, response_mask, config.gate_segment_size
    )
    active = segments.active
    mean_weight = torch.ones_like(mean_gap)
    mean_weight.masked_fill_(mean_gap < config.gate_mean_gap_threshold, config.gate_mean_gap_weight)
    mean_weight.masked_fill_(mean_gap < config.gate_severe_gap_threshold, config.gate_severe_weight)
    tail = active & (gap < config.gate_tail_gap_threshold)
    tail_count = segments.segment_sum(tail.to(gap.dtype))
    tail_fraction = (tail_count / config.gate_tail_count).clamp(max=1.0)
    # Keep the severe weight representable at saturation even for 1e-8 in fp32.
    tail_weight = (1.0 - tail_fraction) + config.gate_severe_weight * tail_fraction
    segment_weight = torch.where(advantage_sum < 0, torch.minimum(mean_weight, tail_weight), 1.0)
    raw = torch.where(active & (gap < 0), segment_weight[segments.ids], 1.0)

    mass = segments.response_sum(torch.where(active, raw, 0.0))
    scale = segments.response_sum(active.to(gap.dtype)) / mass.clamp_min(config.gate_severe_weight)
    weights = torch.where(active, raw * scale[segments.rows], 1.0)
    gated = raw < 1.0
    if isinstance(delta, torch.Tensor):
        return weights.view_as(delta), gated.view_as(delta)
    return list(weights.split_with_sizes(segments.lengths)), list(
        gated.split_with_sizes(segments.lengths)
    )


def _repair_terms(
    delta: Responses, advantages: Responses, response_mask: Responses, config: TriageConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return eligible violations and a mask for the full Repair denominator."""
    _, _, mean_gap, advantage_sum, counts = _segment_stats(
        delta, advantages, response_mask, config.repair_segment_size
    )
    violation = torch.relu(config.repair_gap_threshold - mean_gap)
    return torch.where(advantage_sum > 0, violation, 0.0), counts > 0


def _repair_penalty(q: torch.Tensor, beta: float) -> torch.Tensor:
    # Rationalize sqrt(1 + (q / beta)^2) - 1 to avoid cancellation near zero.
    # hypot also avoids overflow from squaring large violations.
    # Widen just the per-segment scalars so the denominator and its derivative
    # stay representable even for extreme fp32 beta values.
    v = q.double()
    radius = torch.hypot(v, v.new_tensor(beta))
    return (v * (beta * (v / (radius + beta)))).sum().to(q.dtype)


def compute_triage_repair_penalty(
    delta: Responses, advantages: Responses, response_mask: Responses, config: TriageConfig
) -> torch.Tensor:
    """Sum one-sided pseudo-Huber penalties before dividing by all valid segments."""
    violation, _ = _repair_terms(delta, advantages, response_mask, config)
    return _repair_penalty(violation, config.repair_huber_beta)


def _validate_loss_scale(loss_scale: float) -> None:
    if _finite("loss_scale", loss_scale) <= 0:
        raise ConfigurationError("loss_scale must be positive.")


def _check_fp16_gradient(gradient: torch.Tensor) -> None:
    # Autograd casts back to the learner's dtype even though the ratio was computed in fp32.
    if not torch.isfinite(gradient.half()).all():
        raise FloatingPointError("TRIAGE gradient exceeds fp16 range. Use fp32 learner logprobs.")


def _datum_input(datum: tinker.Datum, name: str, lp_T: torch.Tensor, index: int) -> torch.Tensor:
    if name not in datum.loss_fn_inputs:
        raise ValueError(f"TRIAGE datum {index} is missing {name!r} in loss_fn_inputs.")
    value = datum.loss_fn_inputs[name].to_torch()
    if value.shape != lp_T.shape or value.ndim != 1:
        raise ValueError(
            f"TRIAGE datum {index} needs 1D {name} with the same shape as learner logprobs "
            f"(got {value.shape} and {lp_T.shape})."
        )
    return value.to(lp_T)


def compute_triage_loss(
    data_D: Sequence[tinker.Datum],
    logprobs_D: Sequence[torch.Tensor],
    config: TriageConfig,
    *,
    loss_fn: LossFnType = "ppo",
    loss_fn_config: Mapping[str, object] | None = None,
    loss_scale: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute a token-mean gated policy loss and a segment-mean Repair loss.

    The scale applies only to gradients and the returned scalar. Metrics describe
    the unscaled minibatch so they can be pooled by token or segment count.
    """
    low, high = validate_triage_loss_config(loss_fn, loss_fn_config)
    _validate_loss_scale(loss_scale)
    if len(data_D) != len(logprobs_D):
        raise ValueError("TRIAGE needs one learner logprob tensor per datum.")

    delta_D: list[torch.Tensor] = []
    advantages_D: list[torch.Tensor] = []
    masks_D: list[torch.Tensor] = []
    for i, (datum, lp_T) in enumerate(safezip(data_D, logprobs_D)):
        learner_T = lp_T.to(_compute_dtype(lp_T))
        if lp_T.dtype == torch.float16 and learner_T.requires_grad:
            register_multi_grad_hook([learner_T], _check_fp16_gradient, mode="any")
        rollout_T = _datum_input(datum, "logprobs", learner_T, i)
        delta_D.append(learner_T - rollout_T.detach())
        advantages_D.append(_datum_input(datum, "advantages", learner_T, i))
        masks_D.append(_datum_input(datum, "mask", learner_T, i))

    weights_D, gated_D = compute_triage_gate_weights(delta_D, advantages_D, masks_D, config)
    pg_sums: list[torch.Tensor] = []
    for delta_T, adv_T, mask_T, weight_T in safezip(delta_D, advantages_D, masks_D, weights_D):
        active_T = mask_T > 0
        bound = 700.0 if delta_T.dtype == torch.float64 else 80.0
        safe_delta = torch.where(active_T, delta_T, 0.0).clamp_max(bound)
        ratio = safe_delta.exp()
        adv_T = torch.where(active_T, adv_T, 0.0)
        pg_T = -ratio * adv_T
        if loss_fn == "ppo":
            pg_T = torch.maximum(pg_T, -ratio.clamp(low, high) * adv_T)
        pg_sums.append(torch.where(active_T, pg_T * weight_T, 0.0).sum())

    with torch.no_grad():
        active = _flatten(masks_D)[0] > 0
        weights = _flatten(weights_D)[0][active]
        gaps = _flatten(delta_D)[0][active]
        num_tokens = gaps.numel()
        num_gated = _flatten(gated_D)[0].sum().item()
    if pg_sums:
        pg_loss = torch.stack(pg_sums).sum() / max(num_tokens, 1)
    else:
        # Keep the empty batch differentiable for local callers.
        pg_loss = torch.zeros((), requires_grad=True)

    # Reuse the same segment counts for diagnostics and the optimizer denominator.
    with torch.set_grad_enabled(torch.is_grad_enabled() and config.repair_coef > 0):
        violation, valid = _repair_terms(delta_D, advantages_D, masks_D, config)
    num_segments = int(valid.sum().item())
    num_violations = int((violation > 0).sum().item())
    repair_loss = pg_loss.new_zeros(())
    if config.repair_coef > 0 and num_segments:
        repair_loss = _repair_penalty(violation, config.repair_huber_beta) / num_segments
    total_loss = (pg_loss + config.repair_coef * repair_loss) * loss_scale

    metrics: dict[str, float] = {
        "triage/pg_loss": pg_loss.item(),
        "triage/repair_loss": repair_loss.item(),
        "triage/repair_loss_weighted": config.repair_coef * repair_loss.item(),
        "triage/gated_token_frac": num_gated / max(num_tokens, 1),
        "triage/gate_weight_mean": weights.mean().item() if num_tokens else 1.0,
        "triage/gate_weight_min": weights.min().item() if num_tokens else 1.0,
        "triage/gate_weight_max": weights.max().item() if num_tokens else 1.0,
        "triage/active_tokens": float(num_tokens),
        "triage/repair_segments": float(num_segments),
        "triage/repair_active_segment_frac": num_violations / max(num_segments, 1),
        "triage/delta_mean": gaps.mean().item() if num_tokens else 0.0,
        "triage/delta_min": gaps.min().item() if num_tokens else 0.0,
    }
    return total_loss, metrics


def make_triage_loss_fn(
    config: TriageConfig,
    *,
    loss_fn: LossFnType = "ppo",
    loss_fn_config: Mapping[str, object] | None = None,
    loss_scale: float = 1.0,
) -> Callable[[list[tinker.Datum], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Validate before submission and bind a Tinker forward_backward_custom callback."""
    validate_triage_loss_config(loss_fn, loss_fn_config)
    _validate_loss_scale(loss_scale)

    def custom_loss(
        data_D: list[tinker.Datum], logprobs_D: list[torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return compute_triage_loss(
            data_D,
            logprobs_D,
            config,
            loss_fn=loss_fn,
            loss_fn_config=loss_fn_config,
            loss_scale=loss_scale,
        )

    return custom_loss


def aggregate_triage_metrics(metrics_list: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Pool minibatch diagnostics by their original denominators, ignoring SDK metrics."""
    rows = [row for row in metrics_list if "triage/active_tokens" in row]
    if not rows:
        return {}
    result: dict[str, float] = {}
    for count, names in (
        ("active_tokens", ("pg_loss", "gated_token_frac", "gate_weight_mean", "delta_mean")),
        ("repair_segments", ("repair_loss", "repair_loss_weighted", "repair_active_segment_frac")),
    ):
        denominator = f"triage/{count}"
        total = sum(row[denominator] for row in rows)
        result[denominator] = total
        for name in names:
            key = f"triage/{name}"
            if total:
                result[key] = sum(row[key] * row[denominator] for row in rows) / total
            else:
                result[key] = 1.0 if name == "gate_weight_mean" else 0.0

    nonempty = [row for row in rows if row["triage/active_tokens"] > 0]
    result["triage/gate_weight_min"] = min(
        (r["triage/gate_weight_min"] for r in nonempty), default=1.0
    )
    result["triage/gate_weight_max"] = max(
        (r["triage/gate_weight_max"] for r in nonempty), default=1.0
    )
    result["triage/delta_min"] = min((r["triage/delta_min"] for r in nonempty), default=0.0)
    return result
