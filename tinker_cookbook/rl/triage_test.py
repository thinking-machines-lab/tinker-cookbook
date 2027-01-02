"""CPU tests for TRIAGE primitives, Tinker's local autograd bridge and RL scheduling."""

import asyncio
import math
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, TypeVar, cast
from unittest.mock import AsyncMock, Mock

import chz
import pytest
import tinker
import torch
from tinker.types import LossFnType
from torch.nn.utils.rnn import pad_sequence

from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.recipes.math_rl.train import CLIConfig
from tinker_cookbook.rl import (
    TriageConfig,
    aggregate_triage_metrics,
    compute_triage_gate_weights,
    compute_triage_loss,
    compute_triage_repair_penalty,
    count_triage_segments,
    make_triage_loss_fn,
    train,
    validate_triage_loss_config,
)
from tinker_cookbook.rl.data_processing import assemble_training_data, trajectory_to_data
from tinker_cookbook.rl.types import (
    PARSE_ERROR_MASKED_METRIC_KEY,
    RLDatasetBuilder,
    RolloutLoop,
    Trajectory,
    TrajectoryGroup,
    Transition,
)

if TYPE_CHECKING:
    from builtins import zip as safezip
else:
    from tinker_cookbook.utils.misc_utils import safezip

DEFAULTS = {
    "gate_segment_size": 64,
    "gate_mean_gap_threshold": -0.15,
    "gate_mean_gap_weight": 0.3,
    "gate_severe_gap_threshold": -0.45,
    "gate_severe_weight": 0.1,
    "gate_tail_gap_threshold": -1.5,
    "gate_tail_count": 2,
    "repair_segment_size": 128,
    "repair_gap_threshold": -0.03,
    "repair_huber_beta": 0.022360679775,
    "repair_coef": 0.015,
}
DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def test_config_round_trip() -> None:
    assert TriageConfig().to_dict() == DEFAULTS
    config = TriageConfig.from_dict({"repair_coef": 0, "gate_segment_size": 5})
    assert chz.asdict(config) == {**DEFAULTS, "repair_coef": 0, "gate_segment_size": 5}
    assert TriageConfig.from_dict(config.to_dict()) == config
    assert chz.Blueprint(TriageConfig).apply(config.to_dict()).make() == config


@pytest.mark.parametrize("name", DEFAULTS)
@pytest.mark.parametrize("value", [True, False, math.nan, math.inf, -math.inf, "1", None, 10**500])
def test_invalid_numbers(name: str, value: object) -> None:
    with pytest.raises(ConfigurationError, match=name):
        TriageConfig.from_dict({name: value})


@pytest.mark.parametrize("data", [None, "0", [], {1: 0}, {"repair_coef": chz.Castable("0")}])
def test_invalid_config_mapping(data: object) -> None:
    with pytest.raises(ConfigurationError):
        TriageConfig.from_dict(data)


@pytest.mark.parametrize(
    "argv,expected",
    [
        ([], None),
        (["triage=TriageConfig"], TriageConfig()),
        (["triage=TriageConfig", "triage.repair_coef=0"], TriageConfig(repair_coef=0)),
        (["triage.repair_coef=0"], TriageConfig(repair_coef=0)),
    ],
)
def test_math_cli(argv: list[str], expected: TriageConfig | None) -> None:
    config = chz.entrypoint(CLIConfig, argv=["loss_fn=ppo", *argv])
    assert config.triage == expected


@pytest.mark.parametrize("name", ["gate_segment_size", "gate_tail_count", "repair_segment_size"])
@pytest.mark.parametrize("value", [0, -1, 1.0])
def test_invalid_integers(name: str, value: float) -> None:
    with pytest.raises(ConfigurationError, match=name):
        TriageConfig.from_dict({name: value})


@pytest.mark.parametrize(
    "options",
    [
        {"gate_mean_gap_threshold": 0.01},
        {"gate_severe_gap_threshold": -0.1},
        {"gate_tail_gap_threshold": 0.1},
        {"gate_severe_weight": 1e-9},
        {"gate_severe_weight": 0.31},
        {"gate_mean_gap_weight": 1.01},
        {"repair_gap_threshold": 0.01},
        {"repair_huber_beta": 0.0},
        {"repair_huber_beta": -0.1},
        {"repair_huber_beta": 1e-50},
        {"repair_coef": 1e50},
        {"repair_coef": -0.1},
        {"unknown": 1},
    ],
)
def test_invalid_config(options: dict[str, float]) -> None:
    with pytest.raises(ConfigurationError):
        TriageConfig.from_dict(options)


def test_clip_bounds() -> None:
    assert validate_triage_loss_config("ppo") == (0.8, 1.2)
    assert validate_triage_loss_config("ppo", {"clip_low_threshold": 1}) == (1, 1.2)
    assert validate_triage_loss_config("ppo", {"clip_high_threshold": 1}) == (0.8, 1)
    assert validate_triage_loss_config("importance_sampling", {}) == (0.8, 1.2)
    with pytest.raises(ConfigurationError, match="importance_sampling"):
        validate_triage_loss_config("importance_sampling", {"clip_low_threshold": 0.8})


@pytest.mark.parametrize(
    "loss_fn", ["stable_reinforce", "cispo", "gspo", "cross_entropy", "dro", "custom"]
)
def test_unsupported_losses(loss_fn: LossFnType) -> None:
    with pytest.raises(
        ConfigurationError, match=r"forward_backward_custom.*ppo.*importance_sampling"
    ):
        validate_triage_loss_config(loss_fn)


@pytest.mark.parametrize(
    "options",
    [
        {"clip_low_threshold": 0},
        {"clip_low_threshold": 1.1},
        {"clip_high_threshold": 0.9},
        {"clip_low_threshold": 1.2, "clip_high_threshold": 0.8},
        {"clip_high_threshold": True},
        {"clip_low_threshold": False},
        {"clip_low_threshold": "0.9"},
        {"clip_low_threshold": -math.inf},
        {"clip_high_threshold": math.inf},
        {"clip_low_threshold": math.nan},
        {"clip_ratio": 0.2},
    ],
)
def test_invalid_clip_options(options: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        make_triage_loss_fn(TriageConfig(), loss_fn_config=options)


@pytest.mark.parametrize("scale", [0, -1, math.inf, -math.inf, math.nan, True])
def test_invalid_loss_scale(scale: float) -> None:
    with pytest.raises(ConfigurationError, match="loss_scale"):
        make_triage_loss_fn(TriageConfig(), loss_scale=scale)
    with pytest.raises(ConfigurationError, match="loss_scale"):
        compute_triage_loss([], [], TriageConfig(), loss_scale=scale)


def test_segment_alignment() -> None:
    # The first two active tokens share a segment despite straddling index 3.
    # A whole inactive segment between turns contributes nothing.
    masks = [torch.tensor([0, 0, 1, 1, 0, 0, 0, 0, 1]), torch.zeros(3), torch.empty(0)]
    assert count_triage_segments(masks, 3).item() == 2
    assert count_triage_segments(pad_sequence(masks, batch_first=True), 3).item() == 2
    assert count_triage_segments([masks[0][:4]], 3).item() == 1
    assert count_triage_segments(masks, 1).item() == 3
    with pytest.raises(ConfigurationError):
        count_triage_segments(masks, True)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (3, 0), (2, 3)])
def test_empty_and_masked_batches(shape: tuple[int, int]) -> None:
    delta = torch.zeros(shape, requires_grad=True)
    mask = torch.zeros_like(delta)
    config = TriageConfig()
    assert count_triage_segments(mask, 2).item() == 0
    weights, gated = compute_triage_gate_weights(delta, mask, mask, config)
    torch.testing.assert_close(weights, torch.ones_like(delta))
    assert not gated.any()
    loss = compute_triage_repair_penalty(delta, mask, mask, config)
    assert loss.item() == 0
    torch.autograd.backward(loss)
    torch.testing.assert_close(delta.grad, mask)
    assert count_triage_segments([], 3).item() == 0
    assert compute_triage_gate_weights([], [], [], config) == ([], [])
    assert compute_triage_repair_penalty([], [], [], config).item() == 0


def test_packed_empty_gradients() -> None:
    rows = [torch.empty(0, requires_grad=True) for _ in range(3)]
    penalty = compute_triage_repair_penalty([rows[0]], [rows[1]], [rows[2]], TriageConfig())
    torch.autograd.backward(penalty)
    for row in rows:
        assert row.grad is not None and row.grad.numel() == 0


def test_inconsistent_segment_inputs() -> None:
    padded = torch.ones(2, 3)
    packed = list(padded.unbind())
    with pytest.raises(ValueError, match="padded"):
        count_triage_segments(padded[0], 2)
    with pytest.raises(ValueError, match="1D"):
        count_triage_segments([padded], 2)
    with pytest.raises(ValueError, match="packed"):
        compute_triage_repair_penalty(padded, packed, padded, TriageConfig())
    with pytest.raises(ValueError, match="shapes"):
        compute_triage_gate_weights(padded, padded, padded.T, TriageConfig())
    with pytest.raises(ValueError, match="lengths"):
        compute_triage_gate_weights(packed, packed[:1], packed, TriageConfig())


@pytest.mark.parametrize(
    "gap, advantage, raw",
    [
        (-2, 1, 1),
        (-2, 0, 1),
        (0.1, -1, 1),
        (-0.15, -1, 1),
        (-0.2, -1, 0.3),
        (-0.45, -1, 0.3),
        (-0.5, -1, 0.1),
    ],
)
def test_gate_mean_regimes(gap: float, advantage: float, raw: float) -> None:
    delta = torch.tensor([[gap, 0.1]], dtype=torch.float64, requires_grad=True)
    advantages = torch.full_like(delta, advantage, requires_grad=True)
    w, gated = compute_triage_gate_weights(
        delta, advantages, torch.ones_like(delta), TriageConfig(gate_segment_size=1)
    )
    assert not w.requires_grad and not gated.requires_grad
    torch.testing.assert_close(w[0], w.new_tensor([raw, 1]) * (2 / (raw + 1)))
    assert torch.equal(gated, torch.tensor([[raw < 1, False]]))


@pytest.mark.parametrize("tails,raw", [(0, 1), (1, 0.55), (2, 0.1), (3, 0.1)])
def test_gate_tail_ramp(tails: int, raw: float) -> None:
    # A large positive gap prevents the mean gate from firing.
    delta = torch.tensor([[-2.0] * tails + [-0.01] * (4 - tails) + [8.0]])
    mask = torch.ones_like(delta)
    w, gated = compute_triage_gate_weights(delta, -mask, mask, TriageConfig())
    torch.testing.assert_close(w[0], w.new_tensor([raw] * 4 + [1]) * (5 / (4 * raw + 1)))
    assert torch.equal(gated, torch.tensor([[raw < 1] * 4 + [False]]))


def test_gate_minimum_and_long_response_mass() -> None:
    # Mean -0.25 gives 0.3, below the one-tail weight of 0.55.
    delta = torch.tensor([[-2.0, 1.5]])
    mask = torch.ones_like(delta)
    w, _ = compute_triage_gate_weights(delta, -mask, mask, TriageConfig())
    assert (w[0, 0] / w[0, 1]).item() == pytest.approx(0.3)
    mask = torch.ones(1, 65536)
    w, gated = compute_triage_gate_weights(
        -2 * mask, -mask, mask, TriageConfig(gate_severe_weight=1e-8)
    )
    assert gated.all()
    torch.testing.assert_close(w, mask, atol=1e-6, rtol=0)

    # Isolate tail saturation with a positive mean and an ungated reference token.
    delta = torch.tensor([[-2.0, -2.0, 5.0]])
    mask = torch.ones_like(delta)
    w, _ = compute_triage_gate_weights(delta, -mask, mask, TriageConfig(gate_severe_weight=1e-8))
    assert (w[0, 0] / w[0, 2]).item() == pytest.approx(1e-8, abs=1e-14)


def _scalar_gate(
    gaps: list[float], advantages: list[float], mask: list[float], config: TriageConfig
) -> tuple[list[float], list[bool]]:
    """Independent row oracle using only Python scalars."""
    raw = [1.0] * len(gaps)
    active = [i for i, value in enumerate(mask) if value > 0]
    if active:
        size = config.gate_segment_size
        for start in range(active[0], len(gaps), size):
            indices = [i for i in active if start <= i < start + size]
            if sum(advantages[i] for i in indices) >= 0:
                continue
            mean = sum(gaps[i] for i in indices) / len(indices)
            weight = 1.0
            if mean < config.gate_severe_gap_threshold:
                weight = config.gate_severe_weight
            elif mean < config.gate_mean_gap_threshold:
                weight = config.gate_mean_gap_weight
            tails = sum(gaps[i] < config.gate_tail_gap_threshold for i in indices)
            fraction = min(1, tails / config.gate_tail_count)
            weight = min(weight, 1 - fraction + config.gate_severe_weight * fraction)
            for i in indices:
                if gaps[i] < 0:
                    raw[i] = weight
        scale = len(active) / sum(raw[i] for i in active)
    else:
        scale = 1.0
    return [w * scale if m > 0 else 1.0 for w, m in safezip(raw, mask)], [w < 1 for w in raw]


def test_nonfinite_padding_and_multiturn_oracle() -> None:
    delta = torch.tensor(
        [[math.nan, -2, math.inf, 0.2, -0.3, -math.inf, -0.1], [-0.4, 0, -0.3, math.nan, 0, 0, 0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    mask = torch.tensor([[0, 1, 0, 1, 1, 0, 1], [1, 1, 1, 0, 0, 0, 0]])
    adv = torch.tensor(
        [[math.nan, -1, math.inf, -1, -1, math.nan, -1], [1, 1, 1, math.inf, 0, 0, 0]]
    )
    config = TriageConfig(gate_segment_size=3, repair_segment_size=3)
    weights, gated = compute_triage_gate_weights(delta, adv, mask, config)
    rows = [delta[0], delta[1, :4]]
    advantages = [adv[0], adv[1, :4]]
    masks = [mask[0], mask[1, :4]]
    packed_w, packed_g = compute_triage_gate_weights(rows, advantages, masks, config)
    for i, (row, a, m) in enumerate(safezip(rows, advantages, masks)):
        expected, flags = _scalar_gate(
            [x.item() for x in row], [x.item() for x in a], [x.item() for x in m], config
        )
        torch.testing.assert_close(packed_w[i], row.new_tensor(expected))
        assert torch.equal(packed_g[i], torch.tensor(flags))
        torch.testing.assert_close(packed_w[i], weights[i, : len(row)])
        torch.testing.assert_close(packed_g[i], gated[i, : len(row)])
    penalty = compute_triage_repair_penalty(delta, adv, mask, config)
    torch.testing.assert_close(
        penalty, compute_triage_repair_penalty(rows, advantages, masks, config)
    )
    assert torch.isfinite(penalty) and penalty > 0
    torch.autograd.backward(penalty)
    assert delta.grad is not None and torch.isfinite(delta.grad).all()
    assert not delta.grad[mask == 0].any()
    assert (delta.grad[1, :3] < 0).all()


def test_repair_formula_and_gradcheck() -> None:
    config = TriageConfig(repair_segment_size=2, repair_huber_beta=0.2)
    delta = torch.tensor(
        [[-0.5, 0.1, -0.01, 0, -1, -1, -1, -1]], dtype=torch.float64, requires_grad=True
    )
    adv = torch.tensor([[1, 1, 1, 1, -1, -1, 1, -1]])
    mask = torch.ones_like(adv)

    def penalty(x: torch.Tensor) -> torch.Tensor:
        return compute_triage_repair_penalty(x, adv, mask, config)

    assert penalty(delta).item() == pytest.approx(0.2**2 * (math.sqrt(1 + (0.17 / 0.2) ** 2) - 1))
    assert torch.autograd.gradcheck(penalty, (delta,))
    torch.autograd.backward(penalty(delta))
    assert delta.grad is not None and not delta.grad[0, 2:].any()


@pytest.mark.parametrize("q", [1e-6, 1e20])
def test_repair_fp32_extremes(q: float) -> None:
    delta = torch.tensor([[-q]], requires_grad=True)
    mask = torch.ones_like(delta)
    config = TriageConfig(repair_gap_threshold=0)
    beta = config.repair_huber_beta
    penalty = compute_triage_repair_penalty(delta, mask, mask, config)
    expected = beta * q**2 / (math.hypot(q, beta) + beta)
    assert penalty.item() == pytest.approx(expected, rel=1e-6, abs=0)
    torch.autograd.backward(penalty)
    assert delta.grad is not None
    assert delta.grad.item() == pytest.approx(-beta * q / math.hypot(q, beta))


def test_packed_repair_finite_differences() -> None:
    rows = [
        torch.tensor(row, dtype=torch.float64, requires_grad=True)
        for row in [[0, -0.4, 0, -0.2, -0.7], [-1.0, 0.1]]
    ]
    masks = [torch.tensor([0, 1, 0, 1, 1]), torch.ones(2)]

    def penalty() -> torch.Tensor:
        return compute_triage_repair_penalty(
            rows, masks, masks, TriageConfig(repair_segment_size=3)
        )

    torch.autograd.backward(penalty())
    h = 1e-6
    with torch.no_grad():
        for row in rows:
            assert row.grad is not None
            for i in range(len(row)):
                original = row[i].item()
                row[i] = original + h
                plus = penalty().item()
                row[i] = original - h
                minus = penalty().item()
                row[i] = original
                assert row.grad[i].item() == pytest.approx((plus - minus) / (2 * h), abs=1e-9)


def _trajectory(*turns: int) -> Trajectory:
    """Each turn appends an observation and abs(n) actions. Negative n marks a parse error."""
    prompt = [1, 2]
    transitions: list[Transition] = []
    for i, n in enumerate(turns):
        tokens = [3] * abs(n)
        transitions.append(
            Transition(
                ob=tinker.ModelInput.from_ints(prompt),
                ac=TokensWithLogprobs(
                    tokens=tokens, maybe_logprobs=[-1.0] * len(tokens), sequence_id=str(i)
                ),
                reward=0.0,
                episode_done=i == len(turns) - 1,
                metrics={PARSE_ERROR_MASKED_METRIC_KEY: 1} if n < 0 else {},
            )
        )
        prompt = [*prompt, *tokens, 4]
    return Trajectory(transitions=transitions, final_ob=tinker.ModelInput.empty())


def _datum(adv_T: torch.Tensor, mask_T: torch.Tensor | None = None) -> tinker.Datum:
    """Synthetic per-token advantages with zero sampler log probabilities."""
    n = len(adv_T)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1] * n),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.ones(n, dtype=torch.long)),
            "logprobs": tinker.TensorData.from_torch(torch.zeros(n)),
            "advantages": tinker.TensorData.from_torch(adv_T.float()),
            "mask": tinker.TensorData.from_torch(
                torch.ones(n) if mask_T is None else mask_T.float()
            ),
        },
    )


def _forward(logprobs_D: list[torch.Tensor]) -> tinker.ForwardBackwardOutput:
    return tinker.ForwardBackwardOutput(
        loss_fn_output_type="ArrayRecord",
        loss_fn_outputs=[{"logprobs": tinker.TensorData.from_torch(lp)} for lp in logprobs_D],
    )


_Callback = Callable[
    [list[tinker.Datum], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]
]


class _LocalSDK(tinker.TrainingClient):
    """Exercise the SDK's local autograd step without constructing a service client."""

    @classmethod
    def compute(
        cls, data: list[tinker.Datum], callback: _Callback, output: tinker.ForwardBackwardOutput
    ) -> tuple[list[tinker.Datum], float, dict[str, float]]:
        result = cls._compute_custom_loss(data, callback, output)
        return result.data, result.loss_sum, result.metrics


@pytest.mark.parametrize("active", [False, True])
def test_sdk_mixed_empty_and_masked_rows(active: bool) -> None:
    data = [
        _datum(torch.empty(0)),
        _datum(torch.tensor([math.nan, 1.0, math.inf]), torch.tensor([0, active, 0])),
        _datum(torch.zeros(1), torch.tensor([active])),
    ]
    lp = [torch.empty(0), torch.tensor([math.nan, -0.25, math.inf]), torch.zeros(1)]
    config = TriageConfig()
    rows = [row.requires_grad_() for row in lp]
    loss, metrics = compute_triage_loss(data, rows, config)
    torch.autograd.backward(loss)
    linear, sdk_loss, sdk_metrics = _LocalSDK.compute(
        data, make_triage_loss_fn(config), _forward([row.detach() for row in rows])
    )
    assert sdk_loss == loss.item() and sdk_metrics == metrics
    assert all(math.isfinite(v) for v in metrics.values())
    assert metrics["triage/active_tokens"] == metrics["triage/repair_segments"] == 2 * active
    for datum, row in safezip(linear, rows):
        assert row.grad is not None
        torch.testing.assert_close(datum.loss_fn_inputs["weights"].to_torch(), -row.grad)
    assert rows[1].grad is not None and not rows[1].grad[[0, 2]].any()
    assert rows[2].grad is not None and not rows[2].grad.any()
    if active:
        assert loss.item() < 0
    else:
        assert loss.item() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_segment_advantage_sign_and_mixed_precision(dtype: torch.dtype) -> None:
    # After KL shaping individual tokens can disagree with their segment's sign.
    # The final segment sums to zero. Only the first gates and only the second repairs.
    adv = torch.tensor([1.0, -1.0001, -1.0, 1.0001, 1.0, -1.0])
    datum = _datum(adv)
    sampler = torch.full_like(adv, -0.8001)
    datum.loss_fn_inputs["logprobs"] = tinker.TensorData.from_torch(sampler)
    lp = torch.full((6,), -1.0, dtype=dtype, requires_grad=True)
    config = TriageConfig(gate_segment_size=2, repair_segment_size=2, repair_coef=1.0)
    loss, metrics = compute_triage_loss(
        [datum], [lp], config, loss_fn="importance_sampling", loss_scale=0.5
    )
    assert loss.dtype == torch.float32
    assert (
        metrics["triage/gated_token_frac"] == metrics["triage/repair_active_segment_frac"] == 1 / 3
    )
    gap = -1.0 - sampler[0].item()
    assert metrics["triage/delta_mean"] == pytest.approx(gap)
    q = config.repair_gap_threshold - gap
    weights = torch.tensor([0.3, 0.3, 1, 1, 1, 1]) * (6 / 4.6)
    gradient = -adv * math.exp(gap) * weights / 6
    gradient[2:4] -= q / math.sqrt(1 + (q / config.repair_huber_beta) ** 2) / (3 * 2)
    torch.autograd.backward(loss)
    torch.testing.assert_close(lp.grad, (gradient * 0.5).to(dtype))


def test_discounted_kl_with_masked_padding() -> None:
    datum = _datum(torch.zeros(5), torch.tensor([0, 1, 1, 1, 1]))
    client = Mock()
    client.sample.return_value.coroutine = AsyncMock(
        return_value=Mock(
            prompt_logprobs=[None, None, -1.0, -5.0, -4.0, -2.0],
            prompt_cache_hit_tokens=0,
            sequences=[],
        )
    )
    data = [_datum(torch.empty(0)), datum]
    post, _ = asyncio.run(train.compute_post_kl(data, client))
    assert post["kl_pre_post_v1"] == 3
    kl, _ = asyncio.run(train.incorporate_kl_penalty(data, client, 1.0, 0.5))
    assert kl["kl_policy_base"] == 3
    assert datum.loss_fn_inputs["advantages"].data == [0.4375, 0.875, -2.25, -0.5, 1.0]
    config = TriageConfig(gate_segment_size=2, repair_segment_size=2)
    _, metrics = compute_triage_loss(data, [torch.empty(0), torch.full((5,), -0.2)], config)
    assert metrics["triage/gated_token_frac"] == metrics["triage/repair_active_segment_frac"] == 0.5
    with pytest.raises(ValueError, match="active token"):
        asyncio.run(train.incorporate_kl_penalty([_datum(torch.zeros(5))], client, 1.0, 0.5))


def test_all_masked_kl_has_no_distribution() -> None:
    data = [_datum(torch.empty(0)), _datum(torch.ones(2), torch.zeros(2))]
    client = Mock()
    assert train.compute_kl_sample_train(data, [torch.empty(0), torch.zeros(2)]) == {}
    assert asyncio.run(train.incorporate_kl_penalty(data, client, 1.0, 0.5))[0] == {}
    assert asyncio.run(train.compute_post_kl(data, client))[0] == {}
    client.sample.assert_not_called()


def test_sdk_custom_loss_preserves_masks_and_returns_negative_gradients() -> None:
    group = TrajectoryGroup(
        trajectories_G=[_trajectory(2, -2, 1), _trajectory(-2), _trajectory(2), _trajectory(1)],
        final_rewards_G=[1, 1, 0, -1],
        metrics_G=[{}, {}, {}, {}],
    )
    data, _ = assemble_training_data([group], [torch.tensor([1.0, 1.0, 0.0, -1.0])])
    assert data[0].loss_fn_inputs["mask"].data == [0, 1, 1, 0, 0, 0, 0, 1]
    assert not data[1].loss_fn_inputs["mask"].to_torch().any()
    logprobs = [d.loss_fn_inputs["logprobs"].to_torch() for d in data]
    logprobs[0] = logprobs[0] - 0.25
    config = TriageConfig(repair_segment_size=3)
    callback = make_triage_loss_fn(config)
    linear_data, _, metrics = _LocalSDK.compute(data, callback, _forward(logprobs))
    assert metrics["triage/active_tokens"] == 6
    assert metrics["triage/repair_segments"] == 4
    assert metrics["triage/repair_active_segment_frac"] == 0.5
    # Two positive segments contain two and one active tokens respectively.
    pg = math.exp(-0.25) / 6
    repair = config.repair_coef * 0.22 / math.sqrt(1 + (0.22 / config.repair_huber_beta) ** 2) / 4
    expected = [
        [0, pg + repair / 2, pg + repair / 2, 0, 0, 0, 0, pg + repair],
        [0, 0, 0],
        [0, 0, 0],
        [0, -1 / 6],
    ]
    for datum, weights in safezip(linear_data, expected):
        assert datum.loss_fn_inputs["weights"].data == pytest.approx(weights)
    # Every input in this second call has zero gradient.
    masked, loss, _ = _LocalSDK.compute(data[1:3], callback, _forward(logprobs[1:3]))
    assert loss == 0
    assert all(not d.loss_fn_inputs["weights"].to_torch().any() for d in masked)


@pytest.mark.parametrize("loss_fn", ["ppo", "importance_sampling"])
def test_zero_gap_matches_token_mean(loss_fn: LossFnType) -> None:
    adv = torch.tensor([1.0, -2.0, 4.0, 3.0])
    mask = torch.tensor([1, 1, 0, 1])
    lp = torch.zeros_like(adv, requires_grad=True)
    loss, metrics = compute_triage_loss([_datum(adv, mask)], [lp], TriageConfig(), loss_fn=loss_fn)
    assert loss.item() == (-(adv * mask).sum() / 3).item()
    torch.autograd.backward(loss)
    torch.testing.assert_close(lp.grad, -adv * mask / 3, rtol=0, atol=0)
    assert metrics["triage/gated_token_frac"] == metrics["triage/repair_loss"] == 0
    assert metrics["triage/gate_weight_mean"] == 1


@pytest.mark.parametrize("loss_fn", ["ppo", "importance_sampling"])
def test_clipping_both_signs_and_scaling(loss_fn: LossFnType) -> None:
    adv = torch.tensor([1, -1, 1, -1])
    lp = torch.tensor([1.5, 1.5, 0.5, 0.5], dtype=torch.float64).log().requires_grad_()
    ppo = loss_fn == "ppo"
    options = {"clip_low_threshold": 0.7, "clip_high_threshold": 1.4} if ppo else None
    callback = make_triage_loss_fn(
        TriageConfig(repair_coef=0), loss_fn=loss_fn, loss_fn_config=options, loss_scale=0.5
    )
    loss, metrics = callback([_datum(adv)], [lp])
    expected = (-1.4 + 1.5 - 0.5 + 0.7) / 4 if ppo else 0
    assert loss.item() == pytest.approx(expected / 2)
    assert metrics["triage/pg_loss"] == pytest.approx(expected)
    torch.autograd.backward(loss)
    gradient = lp.new_tensor([0 if ppo else -1.5, 1.5, -0.5, 0 if ppo else 0.5]) / 8
    torch.testing.assert_close(lp.grad, gradient)


@pytest.mark.parametrize("coef", [0.0, 0.015])
def test_gate_and_repair_normalization(coef: float) -> None:
    config = TriageConfig(gate_segment_size=2, repair_segment_size=2, repair_coef=coef)
    adv = torch.tensor([-1, -1, 1, 1])
    delta = torch.tensor([-1.0, 0.0, -0.2, -0.2], dtype=torch.float64, requires_grad=True)
    loss, metrics = compute_triage_loss([_datum(adv)], [delta], config)
    # PPO clips the first token at 0.8. Gate preserves total mass across all four tokens.
    scale = 4 / 3.1
    pg = (0.8 * 0.1 + 1 - 2 * math.exp(-0.2)) * scale / 4
    beta = config.repair_huber_beta
    repair = beta**2 * (math.sqrt(1 + (0.17 / beta) ** 2) - 1) / 2 if coef else 0
    assert metrics["triage/gated_token_frac"] == 0.25
    assert metrics["triage/gate_weight_min"] == pytest.approx(0.1 * scale)
    assert metrics["triage/gate_weight_max"] == pytest.approx(scale)
    assert metrics["triage/repair_segments"] == 2
    assert metrics["triage/repair_active_segment_frac"] == 0.5
    assert metrics["triage/repair_loss"] == pytest.approx(repair)
    assert metrics["triage/repair_loss_weighted"] == pytest.approx(coef * repair)
    assert loss.item() == pytest.approx(pg + coef * repair)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("loss_fn", ["ppo", "importance_sampling"])
def test_extreme_gaps_and_nonfinite_padding(dtype: torch.dtype, loss_fn: LossFnType) -> None:
    delta = torch.tensor(
        [1000, -1000, math.nan, math.inf, -math.inf], dtype=dtype, requires_grad=True
    )
    datum = _datum(torch.tensor([-1, 1, math.inf, math.nan, 1]), torch.tensor([1, 1, 0, 0, 0]))
    loss, metrics = compute_triage_loss(
        [datum], [delta], TriageConfig(repair_segment_size=1), loss_fn=loss_fn
    )
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert torch.isfinite(loss) and all(math.isfinite(x) for x in metrics.values())
    torch.autograd.backward(loss)
    assert delta.grad is not None and torch.isfinite(delta.grad).all()
    assert not delta.grad[2:].any()


def test_importance_sampling_preserves_small_ratios() -> None:
    lp = torch.tensor([-81.0], requires_grad=True)
    loss, _ = compute_triage_loss(
        [_datum(torch.ones(1))], [lp], TriageConfig(repair_coef=0), loss_fn="importance_sampling"
    )
    torch.autograd.backward(loss)
    assert loss.item() == pytest.approx(-math.exp(-81), rel=1e-6, abs=0)
    assert lp.grad is not None and lp.grad.item() == loss.item()


def test_fp16_gradient_overflow_is_explicit() -> None:
    datum = _datum(torch.tensor([-1.0]))
    datum.loss_fn_inputs["logprobs"] = tinker.TensorData.from_torch(torch.tensor([-13.0]))
    lp = torch.tensor([-1.0], dtype=torch.float16, requires_grad=True)
    loss, _ = compute_triage_loss([datum], [lp], TriageConfig())
    assert loss.item() == pytest.approx(math.exp(12))
    with pytest.raises(FloatingPointError, match="fp16"):
        torch.autograd.backward(loss)


def test_loss_empty_and_invalid_data() -> None:
    callback = make_triage_loss_fn(TriageConfig())
    loss, metrics = callback([], [])
    assert loss.shape == () and loss.item() == 0
    torch.autograd.backward(loss)
    assert len(metrics) == 12
    for key, value in metrics.items():
        assert value == (1 if "gate_weight" in key else 0)
    with pytest.raises(ValueError, match="per datum"):
        callback([], [torch.zeros(2)])
    for key in ["logprobs", "mask", "advantages"]:
        datum = _datum(torch.ones(2))
        datum.loss_fn_inputs.pop(key)
        with pytest.raises(ValueError, match=key):
            callback([datum], [torch.zeros(2)])
        datum.loss_fn_inputs[key] = tinker.TensorData.from_torch(torch.ones(3))
        with pytest.raises(ValueError, match="shape"):
            callback([datum], [torch.zeros(2)])


def test_metric_pooling_uses_separate_denominators_and_skips_empty_extrema() -> None:
    config = TriageConfig(repair_segment_size=3, gate_segment_size=2)
    data = [_datum(torch.tensor([-1, -1, 1, 1])), _datum(torch.ones(2))]
    gaps = [torch.tensor([-2.0, 0.5, 0.1, -0.1]), torch.tensor([-0.8, 0.2])]
    rows = [compute_triage_loss([d], [lp], config)[1] for d, lp in safezip(data, gaps)]
    rows[0]["loss:sum"] = 42
    empty = compute_triage_loss([], [], config)[1]
    result = aggregate_triage_metrics([*rows, empty, {"other": 7}])
    assert result == pytest.approx(compute_triage_loss(data, gaps, config)[1], abs=1e-7)
    assert result["triage/active_tokens"] == 6
    assert result["triage/repair_segments"] == 3
    assert result["triage/delta_min"] == -2
    assert result["triage/gated_token_frac"] == pytest.approx(1 / 6)
    assert aggregate_triage_metrics([empty]) == empty
    assert aggregate_triage_metrics([{"unrelated": 1}]) == {}
    positive = compute_triage_loss([data[1]], [torch.ones(2)], config)[1]
    assert aggregate_triage_metrics([positive, empty]) == positive


@pytest.mark.parametrize("dtype", DTYPES)
def test_randomized_packed_and_padded(dtype: torch.dtype) -> None:
    rng = torch.Generator().manual_seed(724)
    for i in range(12):
        lengths = [int(n) for n in torch.randint(0, 38, (i % 5 + 1,), generator=rng)]
        gaps = [torch.randn(n, generator=rng, dtype=dtype, requires_grad=True) for n in lengths]
        adv = [torch.randint(-2, 3, (n,), generator=rng).float() for n in lengths]
        masks = [torch.rand(n, generator=rng) > 0.35 for n in lengths]
        config = TriageConfig(gate_segment_size=1 + i % 7, repair_segment_size=1 + i % 4)
        padded = pad_sequence(gaps, batch_first=True, padding_value=math.nan)
        a = pad_sequence(adv, batch_first=True)
        m = pad_sequence(masks, batch_first=True)
        w, gated = compute_triage_gate_weights(padded, a, m, config)
        weights, flags = compute_triage_gate_weights(gaps, adv, masks, config)
        for j, n in enumerate(lengths):
            torch.testing.assert_close(w[j, :n], weights[j])
            torch.testing.assert_close(gated[j, :n], flags[j])
            active = masks[j]
            assert weights[j][active].sum().item() == pytest.approx(active.sum().item(), rel=1e-6)
        count = count_triage_segments(masks, config.repair_segment_size)
        assert count == count_triage_segments(m, config.repair_segment_size)
        repair = compute_triage_repair_penalty(gaps, adv, masks, config)
        assert repair >= 0
        torch.testing.assert_close(repair, compute_triage_repair_penalty(padded, a, m, config))
        data = [_datum(x, y) for x, y in safezip(adv, masks)]
        loss, metrics = compute_triage_loss(data, gaps, config)
        assert torch.isfinite(loss) and all(math.isfinite(v) for v in metrics.values())
        torch.autograd.backward(loss)
        for row in gaps:
            assert row.grad is not None and torch.isfinite(row.grad).all()


T = TypeVar("T")


class _TrainingClient:
    """Execute the SDK callback on CPU and record submission and consumption separately."""

    def __init__(self, config: train.Config):
        self.config = config
        self.events: list[str] = []
        self.data: list[tinker.Datum] = []
        self.logprobs: list[torch.Tensor] = []
        self.samplers: list[Mock] = []

    def _submit(self, name: str, result: T) -> Coroutine[object, object, T]:
        self.events.append(name)

        async def resolve() -> T:
            self.events.append(f"await {name}")
            return result

        return resolve()

    def forward_backward(
        self,
        data: list[tinker.Datum],
        loss_fn: LossFnType,
        loss_fn_config: dict[str, object] | None,
    ) -> Coroutine[object, object, tinker.ForwardBackwardOutput]:
        assert self.config.triage is None
        assert all("mask" not in d.loss_fn_inputs for d in data)
        assert loss_fn == self.config.loss_fn and loss_fn_config == self.config.loss_fn_config
        output = _forward([d.loss_fn_inputs["logprobs"].to_torch() for d in data])
        return self._submit("standard", output)

    def forward_backward_custom(
        self,
        data: list[tinker.Datum],
        callback: _Callback,
    ) -> Coroutine[object, object, tinker.ForwardBackwardOutput]:
        assert self.config.triage is not None
        assert all("mask" in d.loss_fn_inputs for d in data)
        gap = -0.3 - len(self.data) / 20
        lp = [d.loss_fn_inputs["logprobs"].to_torch() + gap for d in data]
        self.data.extend(data)
        self.logprobs.extend(lp)
        output = _forward(lp)
        _, loss, observed = _LocalSDK.compute(data, callback, output)
        unscaled, metrics = compute_triage_loss(
            data,
            lp,
            self.config.triage,
            loss_fn=self.config.loss_fn,
            loss_fn_config=self.config.loss_fn_config,
        )
        assert loss == pytest.approx(unscaled.item())
        assert observed == metrics
        output.metrics.update(observed)
        output.metrics["loss:sum"] = loss
        return self._submit("custom", output)

    def optim_step(
        self, params: tinker.AdamParams
    ) -> Coroutine[object, object, tinker.OptimStepResponse]:
        assert params.learning_rate == self.config.learning_rate
        return self._submit("optim", tinker.OptimStepResponse(metrics={"optim/norm": 7.0}))

    def save_weights_and_get_sampling_client(
        self, kind: str, record_stability_info: bool
    ) -> Coroutine[object, object, Mock]:
        assert not record_stability_info
        sampler = Mock(spec=tinker.SamplingClient, kind=kind)
        sampler.sample = AsyncMock(
            return_value=Mock(
                sequences=[
                    Mock(
                        tokens=[3, 4], logprobs=[-1.0, -1.0], sequence_id="test", stop_reason="stop"
                    )
                ],
                prompt_cache_hit_tokens=0,
            )
        )
        self.samplers.append(sampler)
        return self._submit(f"publish {kind}", sampler)

    def check_metrics(self, metrics: dict[str, float]) -> None:
        assert metrics["optim/norm"] == 7 and "loss:sum" not in metrics
        observed = {k: v for k, v in metrics.items() if k.startswith("triage/")}
        if self.config.triage is None:
            assert not observed
        else:
            _, expected = compute_triage_loss(
                self.data,
                self.logprobs,
                self.config.triage,
                loss_fn=self.config.loss_fn,
                loss_fn_config=self.config.loss_fn_config,
            )
            assert observed == pytest.approx(expected, abs=1e-7)


def _config(
    triage: TriageConfig | None,
    *,
    substeps: int = 2,
    streaming: bool = False,
    off_policy: bool = False,
) -> train.Config:
    return train.Config(
        learning_rate=1e-5,
        dataset_builder=Mock(),
        model_name="test",
        recipe_name="triage_test",
        max_tokens=8,
        log_path="unused",
        num_groups_to_log=0,
        loss_fn="ppo",
        loss_fn_config={"clip_low_threshold": 0.9},
        triage=triage,
        num_substeps=substeps,
        async_config=train.AsyncConfig(sampling_steps_ahead=1, groups_per_batch=4)
        if off_policy
        else None,
        stream_minibatch_config=train.StreamMinibatchConfig(groups_per_batch=4, num_minibatches=2)
        if streaming
        else None,
    )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("substeps", [1, 2])
def test_train_step(enabled: bool, substeps: int) -> None:
    config = _config(TriageConfig() if enabled else None, substeps=substeps)
    client = _TrainingClient(config)
    data = trajectory_to_data(_trajectory(2, -1, 1), 1.0) + trajectory_to_data(_trajectory(1), -1.0)
    metrics: dict[str, float] = {}
    logprobs = asyncio.run(
        train.train_step(
            data,
            cast(tinker.TrainingClient, client),
            config.learning_rate,
            substeps,
            config.loss_fn,
            config.loss_fn_config,
            metrics=metrics,
            triage=config.triage,
        )
    )
    assert [len(lp) for lp in logprobs] == [d.model_input.length for d in data]
    assert all("mask" in d.loss_fn_inputs for d in data)
    which = "custom" if enabled else "standard"
    assert (
        client.events == [which, "optim"] * substeps + [f"await {which}", "await optim"] * substeps
    )
    client.check_metrics(metrics)


def test_empty_train_step_submits_nothing() -> None:
    client = Mock()
    result = asyncio.run(train.train_step([], client, 1e-5, 1, "ppo", triage=TriageConfig()))
    assert result == [] and not client.mock_calls


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("off_policy", [False, True])
def test_training_and_publish(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, streaming: bool, off_policy: bool
) -> None:
    config = _config(
        TriageConfig(repair_segment_size=2) if enabled else None,
        streaming=streaming,
        off_policy=off_policy,
    )
    client = _TrainingClient(config)
    training_client = cast(tinker.TrainingClient, client)
    checkpoint = Mock()
    checkpoint.should_save_periodic.return_value = False
    monkeypatch.setattr(train, "print_group", Mock())
    groups = [
        TrajectoryGroup(
            trajectories_G=[_trajectory(n), _trajectory(1)],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )
        for n in range(1, 5)
    ]
    loop = Mock()
    loop.logging_tags.return_value = []
    which = "custom" if enabled else "standard"
    kind = "inflight" if off_policy else "snapshot"
    publish = f"publish {kind}"
    if streaming:
        queue: asyncio.Queue[train.WrappedTrajectoryGroup] = asyncio.Queue()
        for group in groups:
            queue.put_nowait(
                train.WrappedTrajectoryGroup(
                    trajectory_group=group,
                    rollout_loop=loop,
                    sampling_client_step=0,
                    metrics={"time/trajectory_group_worker_loop/total": 1.0},
                )
            )
        result = asyncio.run(
            train.do_train_step_streaming_and_get_sampling_client(
                config, 0, queue, training_client, checkpoint, None, Mock()
            )
        )
        assert result is not None
        sampler, metrics, consumed = result
        assert len(consumed) == 4 and queue.empty()
        # TRIAGE needs a single token and segment denominator across unequal minibatches.
        calls = [which] if enabled else [which, which]
        substep = [*calls, "optim", *(f"await {call}" for call in calls), "await optim"]
        assert client.events == substep * 2 + [publish, f"await {publish}"]
    else:
        sampler, metrics = asyncio.run(
            train.do_train_step_and_get_sampling_client(
                config, 0, training_client, checkpoint, None, Mock(), [loop] * 4, groups
            )
        )
        assert client.events == (
            [which, "optim"] * 2
            + [publish]
            + [f"await {which}", "await optim"] * 2
            + [f"await {publish}"]
        )
    assert sampler is client.samplers[-1] and client.samplers[-1].kind == kind
    assert "optim/kl_sample_train_v1" in metrics
    client.check_metrics(metrics)


class _Rollout(RolloutLoop):
    async def run(self, policy: TokenCompleter) -> TrajectoryGroup:
        prompt = tinker.ModelInput.from_ints([1, 2])
        actions = await asyncio.gather(policy(prompt, stop=[5]), policy(prompt, stop=[5]))
        return TrajectoryGroup(
            trajectories_G=[
                Trajectory(
                    transitions=[Transition(ob=prompt, ac=action, reward=0.0, episode_done=True)],
                    final_ob=tinker.ModelInput.empty(),
                )
                for action in actions
            ],
            final_rewards_G=[1.0, 0.0],
            metrics_G=[{}, {}],
        )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("off_policy,streaming", [(False, False), (True, False), (True, True)])
def test_outer_loop_metrics(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, off_policy: bool, streaming: bool
) -> None:
    config = _config(
        TriageConfig() if enabled else None, substeps=1, streaming=streaming, off_policy=off_policy
    )
    client = _TrainingClient(config)
    checkpoint = Mock(maybe_save_rolling_async=AsyncMock())
    checkpoint.should_save_periodic.return_value = False
    dataset = Mock()
    # A single group also exercises async shutdown during a partial minibatch.
    dataset.get_batch.return_value = [_Rollout()]
    logger = Mock(store=None)
    monkeypatch.setattr(train, "print_group", Mock())
    run = train.do_async_training if off_policy else train.do_sync_training
    asyncio.run(
        run(
            start_batch=0,
            end_batch=1,
            num_batches=1,
            config=config,
            training_client=cast(tinker.TrainingClient, client),
            kl_reference_client=None,
            evaluators=[],
            dataset=dataset,
            ml_logger=logger,
            tokenizer=Mock(),
            checkpoint_mgr=checkpoint,
        )
    )
    assert client.samplers[0].sample.await_count == 2
    logger.log_metrics.assert_called_once()
    assert logger.log_metrics.call_args.kwargs["step"] == 0
    metrics: dict[str, float] = logger.log_metrics.call_args.args[0]
    client.check_metrics(metrics)
    if enabled:
        assert metrics["triage/active_tokens"] == 4
        assert metrics["triage/repair_segments"] == 2
        assert (
            metrics["triage/gated_token_frac"]
            == metrics["triage/repair_active_segment_frac"]
            == 0.5
        )


@pytest.mark.parametrize("default_loss", [True, False])
def test_main_validates_before_setup(monkeypatch: pytest.MonkeyPatch, default_loss: bool) -> None:
    blueprint = chz.Blueprint(train.Config).apply(
        {
            "learning_rate": 1e-5,
            "dataset_builder": Mock(spec=RLDatasetBuilder),
            "model_name": "test",
            "recipe_name": "test",
            "max_tokens": 5,
            "log_path": "unused",
            "triage": TriageConfig(),
        }
    )
    if not default_loss:
        blueprint.apply({"loss_fn": "ppo", "loss_fn_config": {"clip_low_threshold": 2.0}})
    config = blueprint.make()
    setup = Mock(side_effect=AssertionError("logging setup ran before validation"))
    monkeypatch.setattr(train.ml_log, "setup_logging", setup)
    with pytest.raises(
        ConfigurationError, match="stable_reinforce" if default_loss else "clip_low_threshold"
    ):
        asyncio.run(train.main(config))
    setup.assert_not_called()
