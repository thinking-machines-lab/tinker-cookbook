"""Numerical equivalence, edge-case, and gradient tests for SDFT vectorized paths."""

from __future__ import annotations

from concurrent.futures import Future
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import tinker
import torch
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture

from tinker_cookbook.distillation.sdft import (
    _build_teacher_forced_sequence,
    _completion_positions,
    _renormalize_topk_datum,
    build_reverse_kl_datums,
    build_topk_distillation_datums,
    compute_sdft_advantages,
    reverse_kl_custom_loss,
)


def _make_datum(
    prompt_tokens: list[int],
    completion_tokens: list[int],
    mask_active: list[bool] | None = None,
) -> tinker.Datum:
    full = prompt_tokens + completion_tokens
    n = len(full) - 1
    if mask_active is None:
        mask_vals = [0.0] * len(prompt_tokens) + [1.0] * len(completion_tokens)
        mask_vals = mask_vals[:n]
    else:
        assert len(mask_active) == n
        mask_vals = [1.0 if active else 0.0 for active in mask_active]
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(full[:-1]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_numpy(np.asarray(full[1:], dtype=np.int64)),
            "logprobs": tinker.TensorData.from_numpy(np.linspace(-2.0, -0.5, n, dtype=np.float32)),
            "advantages": tinker.TensorData.from_numpy(np.zeros(n, dtype=np.float32)),
            "mask": tinker.TensorData.from_numpy(np.asarray(mask_vals, dtype=np.float32)),
        },
    )


def _mock_sampling_client(responses: list[Any]) -> MagicMock:
    def _sample(**kwargs: Any) -> AwaitableConcurrentFuture[Any]:
        prompt_len = kwargs["prompt"].length
        idx = _sample.call_count  # type: ignore[attr-defined]
        _sample.call_count += 1  # type: ignore[attr-defined]
        resp = responses[idx]
        if resp == "match_len":
            topk_entries = kwargs.get("topk_prompt_logprobs")
            if topk_entries is not None:
                resp_obj = MagicMock()
                resp_obj.topk_prompt_logprobs = [
                    [(100 + (pos % 5) + k, -0.4 - 0.3 * k) for k in range(topk_entries)]
                    for pos in range(prompt_len)
                ]
            else:
                resp_obj = [-1.0 - 0.01 * pos for pos in range(prompt_len)]
        else:
            resp_obj = resp
        future: Future[Any] = Future()
        future.set_result(resp_obj)
        return AwaitableConcurrentFuture(future)

    _sample.call_count = 0  # type: ignore[attr-defined]
    client = MagicMock()
    client.sample.side_effect = _sample
    return client


def _mock_logprob_client(logprobs_list: list[list[float | None]]) -> MagicMock:
    def _compute_logprobs(prompt: tinker.ModelInput) -> AwaitableConcurrentFuture[Any]:
        idx = _compute_logprobs.call_count  # type: ignore[attr-defined]
        _compute_logprobs.call_count += 1  # type: ignore[attr-defined]
        future: Future[Any] = Future()
        future.set_result(logprobs_list[idx])
        return AwaitableConcurrentFuture(future)

    _compute_logprobs.call_count = 0  # type: ignore[attr-defined]
    client = MagicMock()
    client.compute_logprobs.side_effect = _compute_logprobs
    return client


def _reference_renormalize(
    datum: tinker.Datum,
    completion_len: int,
    teacher_prompt_len: int,
    topk_all: list[list[tuple[int, float]] | None] | None,
    topk: int,
    vocab_size: int | None,
    skip_first_n_tokens: int,
) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    N = datum.model_input.length
    target_tokens_NK = torch.zeros(N, topk, dtype=torch.long)
    weights_NK = torch.zeros(N, topk, dtype=torch.float32)
    mask = datum.loss_fn_inputs["mask"].to_torch()
    positions = _completion_positions(mask, completion_len)
    n_active = 0
    total_entropy = 0.0
    if positions and topk > 0 and topk_all is not None:
        for t, (student_pos, teacher_offset) in enumerate(positions):
            if t < skip_first_n_tokens:
                continue
            teacher_pos = teacher_prompt_len + teacher_offset
            if teacher_pos >= len(topk_all):
                continue
            topk_entries = topk_all[teacher_pos]
            if topk_entries is None:
                continue
            filtered = [
                (tok_id, lp)
                for tok_id, lp in topk_entries[:topk]
                if vocab_size is None or tok_id < vocab_size
            ]
            if not filtered:
                continue
            k_actual = len(filtered)
            token_ids = torch.tensor([tok_id for tok_id, _ in filtered], dtype=torch.long)
            raw_lps = torch.tensor([lp for _, lp in filtered], dtype=torch.float32)
            log_renorm = raw_lps - torch.logsumexp(raw_lps, dim=0)
            probs = log_renorm.exp()
            target_tokens_NK[student_pos, :k_actual] = token_ids
            weights_NK[student_pos, :k_actual] = probs
            n_active += 1
            total_entropy += -(probs * log_renorm).sum().item()
    return (
        target_tokens_NK.numpy(),
        weights_NK.numpy(),
        len(positions),
        n_active,
        total_entropy,
    )


def _reference_reverse_kl_loss(
    data: list[tinker.Datum],
    logprobs_list: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    total_loss = torch.zeros(())
    sum_kl = 0.0
    sum_ent = 0.0
    sum_pos = 0.0
    for i, datum in enumerate(data):
        student_logp_NK = logprobs_list[i]
        weights_NK = datum.loss_fn_inputs["weights"].to_torch()
        slot_mask_NK = weights_NK > 0
        position_mask_N = slot_mask_NK.any(dim=-1).float()
        safe_weights = weights_NK.clamp(min=1e-30)
        teacher_log_renorm_NK = torch.where(
            slot_mask_NK, torch.log(safe_weights), torch.zeros_like(weights_NK)
        )
        neg_inf = torch.full_like(student_logp_NK, float("-inf"))
        masked_logp = torch.where(slot_mask_NK, student_logp_NK, neg_inf)
        log_p_renorm = torch.log_softmax(masked_logp, dim=-1)
        log_p_renorm = torch.nan_to_num(log_p_renorm, nan=0.0, neginf=0.0)
        p_renorm = log_p_renorm.exp()
        adv_NK = (log_p_renorm - teacher_log_renorm_NK).detach()
        per_pos_NK = p_renorm * adv_NK * slot_mask_NK.float()
        loss_d = (per_pos_NK.sum(dim=-1) * position_mask_N).sum()
        total_loss = total_loss + loss_d
        with torch.no_grad():
            kl_NK = p_renorm * (log_p_renorm - teacher_log_renorm_NK) * slot_mask_NK.float()
            ent_NK = -(p_renorm * log_p_renorm * slot_mask_NK.float())
            sum_kl += (kl_NK.sum(dim=-1) * position_mask_N).sum().item()
            sum_ent += (ent_NK.sum(dim=-1) * position_mask_N).sum().item()
            sum_pos += position_mask_N.sum().item()
    metrics: dict[str, float] = {"sdft/reverse_kl_loss": total_loss.item()}
    if sum_pos > 0:
        metrics["sdft/reverse_kl_mean"] = sum_kl / sum_pos
        metrics["sdft/student_entropy_mean"] = sum_ent / sum_pos
    metrics["sdft/reverse_kl_positions"] = sum_pos
    return total_loss, metrics


def test_build_teacher_forced_sequence_equivalence() -> None:
    prompt = tinker.ModelInput(
        chunks=[
            tinker.EncodedTextChunk(tokens=[1, 2, 3]),
            tinker.EncodedTextChunk(tokens=[4, 5]),
        ]
    )
    assert _build_teacher_forced_sequence(prompt, []) is prompt

    completion = list(range(100, 300))
    ref = prompt
    for tok in completion:
        ref = ref.append_int(tok)
    got = _build_teacher_forced_sequence(prompt, completion)
    assert got.to_ints() == ref.to_ints()
    assert len(got.chunks) == 3


@pytest.mark.parametrize(
    "topk_all,vocab_size,skip_n",
    [
        # Uniform full rows -> fast path
        (
            [
                None,
                *([(10 + pos % 3 + k, -0.2 - 0.5 * k) for k in range(4)] for pos in range(1, 8)),
            ],
            None,
            0,
        ),
        # Uniform rows with extra entries (> topk) -> fast path slices to topk
        (
            [[(10 + pos % 3 + k, -0.1 - 0.4 * k) for k in range(6)] for pos in range(8)],
            None,
            1,
        ),
        # Uniform rows exceeding vocab_size -> falls back to vocab-filtered general path
        (
            [[(50 + pos + k * 3, -0.3 - 0.2 * k) for k in range(4)] for pos in range(8)],
            55,
            0,
        ),
        # Mixed None, empty, short, and full rows -> general path
        (
            [
                None,
                None,
                [(10, -0.5), (11, -1.2)],
                [],
                [(12, -0.2), (13, -0.9), (14, -1.8), (15, -2.5)],
                [(200, -0.1), (16, -0.7)],
                None,
                [(20, -0.4), (21, -0.8), (22, -1.6), (23, -2.1)],
            ],
            None,
            0,
        ),
        # Short teacher response + vocab_size filtering + gapped mask
        (
            [
                None,
                [(5, -0.3), (99, -0.1)],
                [(6, -0.2), (7, -0.8), (100, -0.4)],
                [(99, -0.1), (100, -0.2)],
            ],
            50,
            0,
        ),
        # None topk_all
        (None, None, 0),
    ],
)
def test_renormalize_topk_datum_matches_reference(
    topk_all: list[list[tuple[int, float]] | None] | None,
    vocab_size: int | None,
    skip_n: int,
) -> None:
    # Gapped mask: prompt [0,1], completion at [2, 4, 5, 6] (pos 3 is an unmasked observation)
    datum = _make_datum(
        [1, 2, 3],
        [10, 11, 12, 13, 14, 15],
        mask_active=[False, False, True, False, True, True, True, True],
    )
    mask_np = datum.loss_fn_inputs["mask"].to_numpy()
    got = _renormalize_topk_datum(
        datum=datum,
        mask_np=mask_np,
        completion_len=6,
        teacher_prompt_len=2,
        topk_all=topk_all,
        topk=4,
        vocab_size=vocab_size,
        skip_first_n_tokens=skip_n,
    )
    ref = _reference_renormalize(
        datum=datum,
        completion_len=6,
        teacher_prompt_len=2,
        topk_all=topk_all,
        topk=4,
        vocab_size=vocab_size,
        skip_first_n_tokens=skip_n,
    )
    got_tok, got_w, got_unskipped, got_active, got_ent = got
    ref_tok, ref_w, ref_unskipped, ref_active, ref_ent = ref

    assert got_unskipped == ref_unskipped
    assert got_active == ref_active
    assert got_ent == pytest.approx(ref_ent, abs=1e-5)
    # Active rows match exact token IDs and renormalized probabilities
    active_rows = ref_w.sum(axis=1) > 0
    np.testing.assert_array_equal(got_tok[active_rows, :4], ref_tok[active_rows, :4])
    np.testing.assert_allclose(got_w, ref_w, atol=1e-6, rtol=1e-5)


def test_renormalize_topk_datum_edge_cases() -> None:
    datum = _make_datum([1, 2], [10, 11, 12])
    mask_np = datum.loss_fn_inputs["mask"].to_numpy()

    # topk == 0
    tok, w, unskipped, active, ent = _renormalize_topk_datum(
        datum, mask_np, 3, 2, [[(1, -0.1)]], 0, None, 0
    )
    assert tok.shape == (4, 0)
    assert w.shape == (4, 0)
    assert (unskipped, active, ent) == (0, 0, 0.0)

    # skip_first_n_tokens >= total_unskipped (N=4, mask=[0, 0, 1, 1] -> 2 positions)
    tok, w, unskipped, active, ent = _renormalize_topk_datum(
        datum, mask_np, 3, 2, [[(1, -0.1)]] * 5, 2, None, 10
    )
    assert unskipped == 2
    assert active == 0
    assert w.sum() == 0.0


@pytest.mark.asyncio
async def test_build_topk_and_reverse_kl_datums_match_reference() -> None:
    d0 = _make_datum([1, 2, 3], [10, 11, 12, 13, 14, 15])
    d1 = _make_datum([1, 2], [20, 21])  # all skipped when skip_first_n_tokens=3
    d2 = _make_datum([1, 2, 3, 4], [])  # zero completion tokens

    # Build explicit mixed responses including a short row and a None row
    resp0 = MagicMock()
    resp0.topk_prompt_logprobs = [
        None,
        [(99, -0.1), (98, -0.2), (97, -0.3)],
        [(99, -0.1), (98, -0.2), (97, -0.3)],
        [(10, -0.3), (11, -1.1), (12, -2.2)],
        None,
        [(11, -0.2), (12, -1.5)],
        [(12, -0.5), (13, -0.9), (14, -1.7)],
        [(13, -0.1), (14, -1.0), (15, -2.0)],
        [(14, -0.2), (15, -0.7), (16, -1.8)],
    ]
    resp1 = MagicMock()
    resp1.topk_prompt_logprobs = [[(1, -0.5), (2, -1.0), (3, -1.5)]] * 4
    resp2 = MagicMock()
    resp2.topk_prompt_logprobs = [None] * 4

    teacher_prompts = [
        tinker.ModelInput.from_ints([100, 101]),
        tinker.ModelInput.from_ints([100, 101]),
        tinker.ModelInput.from_ints([100, 101]),
    ]
    meta = [{"group_idx": i} for i in range(3)]
    responses = [resp0, resp1, resp2]

    topk_datums, topk_metrics = await build_topk_distillation_datums(
        data_D=[d0, d1, d2],
        metadata_D=meta,
        teacher_client=_mock_sampling_client(responses),
        teacher_prompts_P=teacher_prompts,
        topk=3,
        skip_first_n_tokens=1,
    )
    rkl_datums, rkl_metrics = await build_reverse_kl_datums(
        data_D=[d0, d1, d2],
        metadata_D=meta,
        teacher_client=_mock_sampling_client(responses),
        teacher_prompts_P=teacher_prompts,
        topk=3,
        skip_first_n_tokens=1,
    )

    assert topk_metrics["sdft/num_datums"] == 3.0
    assert rkl_metrics["sdft/num_datums"] == 3.0
    assert topk_metrics["sdft/total_completion_tokens"] == 6.0
    assert rkl_metrics["sdft/total_completion_positions"] == 3.0

    for got_d, ref_expected_comp_len in zip([topk_datums[0], rkl_datums[0]], [6, 6], strict=True):
        assert got_d.loss_fn_inputs["target_tokens"].to_torch().shape == (8, 3)
        ref = _reference_renormalize(
            datum=d0,
            completion_len=ref_expected_comp_len,
            teacher_prompt_len=2,
            topk_all=resp0.topk_prompt_logprobs,
            topk=3,
            vocab_size=None,
            skip_first_n_tokens=1,
        )
        np.testing.assert_array_equal(
            got_d.loss_fn_inputs["target_tokens"].to_torch().numpy(), ref[0]
        )
        np.testing.assert_allclose(
            got_d.loss_fn_inputs["weights"].to_torch().numpy(), ref[1], atol=1e-6
        )
    assert topk_datums[1].loss_fn_inputs["weights"].to_torch().sum().item() == 0.0
    assert rkl_datums[1].loss_fn_inputs["weights"].to_torch().sum().item() == 0.0


@pytest.mark.asyncio
async def test_compute_sdft_advantages_matches_reference() -> None:
    d0 = _make_datum(
        [1, 2, 3],
        [10, 11, 12, 13, 14, 15],
        mask_active=[False, False, True, False, True, True, True, True],
    )
    d1 = _make_datum([1, 2], [20, 21, 22])
    d2 = _make_datum([1, 2, 3], [])

    raw_lps_0: list[float | None] = [
        None,
        -9.0,
        -9.0,
        -0.5,
        -99.0,
        -1.2,
        None,
        -2.1,
        -0.8,
        -0.4,
    ]
    raw_lps_1: list[float | None] = [None, -5.0, -5.0, -1.0]  # shorter than prompt+completion

    client = _mock_logprob_client([raw_lps_0, raw_lps_1, [None, -1.0, -1.0, -1.0]])
    teacher_prompts = [
        tinker.ModelInput.from_ints([100, 101, 102]),
        tinker.ModelInput.from_ints([100, 101]),
        tinker.ModelInput.from_ints([100, 101, 102]),
    ]
    data = [d0, d1, d2]
    meta = [{"group_idx": i} for i in range(3)]

    metrics = await compute_sdft_advantages(
        data_D=data,
        metadata_D=meta,
        teacher_client=client,
        teacher_prompts_P=teacher_prompts,
        max_context_length=128,
    )

    # Reference computation for d0
    mask0 = d0.loss_fn_inputs["mask"].to_torch().float()
    student_lp0 = d0.loss_fn_inputs["logprobs"].to_torch()
    teacher_lp0 = torch.tensor(
        [lp if lp is not None else 0.0 for lp in raw_lps_0[3:9]], dtype=torch.float32
    )
    ref_adv0 = torch.zeros_like(mask0)
    positions0 = [(p, o) for p, o in _completion_positions(mask0, 6) if o < len(teacher_lp0)]
    for p, o in positions0:
        ref_adv0[p] = teacher_lp0[o] - student_lp0[p]
    got_adv0 = d0.loss_fn_inputs["advantages"].to_torch()
    torch.testing.assert_close(got_adv0, ref_adv0, atol=1e-6, rtol=1e-6)

    # d1 had short teacher response (len 4, prompt_len 2 -> 2 entries -> 0 unmasked beyond prompt?
    # mask1 is [0, 0, 1, 1], offsets [0, 1], both < 2 -> valid!)
    mask1 = d1.loss_fn_inputs["mask"].to_torch().float()
    student_lp1 = d1.loss_fn_inputs["logprobs"].to_torch()
    teacher_lp1 = torch.tensor(raw_lps_1[2:4], dtype=torch.float32)
    ref_adv1 = torch.zeros_like(mask1)
    for p, o in _completion_positions(mask1, 3):
        if o < len(teacher_lp1):
            ref_adv1[p] = teacher_lp1[o] - student_lp1[p]
    torch.testing.assert_close(d1.loss_fn_inputs["advantages"].to_torch(), ref_adv1)

    # d2 had empty completion -> advantages remain zero
    assert d2.loss_fn_inputs["advantages"].to_torch().abs().sum().item() == 0.0

    expected_adv_sum = float((ref_adv0 * mask0).sum().item() + (ref_adv1 * mask1).sum().item())
    expected_mask_sum = float(mask0.sum().item() + mask1.sum().item())
    assert metrics["sdft/mean_advantage"] == pytest.approx(
        expected_adv_sum / expected_mask_sum, abs=1e-6
    )
    assert metrics["sdft/teacher_truncated_count"] == 0.0


@pytest.mark.parametrize(
    "weights_list,dtype",
    [
        # Normal dense top-K rows + prompt zero rows
        (
            [
                torch.tensor(
                    [
                        [0.0, 0.0, 0.0],
                        [0.6, 0.3, 0.1],
                        [0.0, 0.0, 0.0],
                        [0.2, 0.5, 0.3],
                    ],
                    dtype=torch.float32,
                )
            ],
            torch.float32,
        ),
        # Partial slots (short top-K row), zero-weight datum, and mixed batch
        (
            [
                torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.3, 0.0]], dtype=torch.float32),
                torch.zeros((4, 3), dtype=torch.float32),
                torch.tensor(
                    [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.25, 0.25, 0.5]],
                    dtype=torch.float32,
                ),
            ],
            torch.float32,
        ),
        # Float64 student logprobs
        (
            [torch.tensor([[0.0, 0.0], [0.4, 0.6]], dtype=torch.float32)],
            torch.float64,
        ),
    ],
)
def test_reverse_kl_custom_loss_forward_and_backward_match_reference(
    weights_list: list[torch.Tensor],
    dtype: torch.dtype,
) -> None:
    data = [
        tinker.Datum(
            model_input=tinker.ModelInput.from_ints([1] * w.shape[0]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_torch(
                    torch.zeros_like(w, dtype=torch.long)
                ),
                "weights": tinker.TensorData.from_torch(w),
            },
        )
        for w in weights_list
    ]
    torch.manual_seed(42)
    base_logps = [torch.randn(w.shape, dtype=dtype) for w in weights_list]

    lp_ref = [x.clone().detach().requires_grad_(True) for x in base_logps]
    loss_ref, metrics_ref = _reference_reverse_kl_loss(data, lp_ref)
    grads_ref = torch.autograd.grad(loss_ref, lp_ref)

    lp_got = [x.clone().detach().requires_grad_(True) for x in base_logps]
    loss_got, metrics_got = reverse_kl_custom_loss(data, lp_got)
    grads_got = torch.autograd.grad(loss_got, lp_got)

    torch.testing.assert_close(loss_got, loss_ref, atol=1e-6, rtol=1e-5)
    for g_got, g_ref in zip(grads_got, grads_ref, strict=True):
        torch.testing.assert_close(g_got, g_ref, atol=1e-6, rtol=1e-5)

    assert set(metrics_got.keys()) == set(metrics_ref.keys())
    for key in metrics_ref:
        assert metrics_got[key] == pytest.approx(metrics_ref[key], abs=1e-6)


def test_reverse_kl_custom_loss_weights_requires_grad() -> None:
    class _GradWeights:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._t = tensor

        def to_torch(self) -> torch.Tensor:
            return self._t

    w = torch.tensor([[0.0, 0.0], [0.3, 0.7]], dtype=torch.float32, requires_grad=True)
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.zeros((2, 2), dtype=torch.long)),
            "weights": tinker.TensorData.from_torch(w.detach()),
        },
    )
    datum.loss_fn_inputs["weights"] = _GradWeights(w)  # type: ignore[assignment]
    logps = [torch.tensor([[-0.5, -1.2], [-0.8, -0.4]], dtype=torch.float32, requires_grad=True)]
    loss, metrics = reverse_kl_custom_loss([datum], logps)  # type: ignore[arg-type]
    assert torch.isfinite(loss)
    assert "sdft/reverse_kl_mean" in metrics
    loss.backward()
    assert logps[0].grad is not None
    assert torch.isfinite(logps[0].grad).all()
    assert w.grad is None


def test_reverse_kl_custom_loss_all_zero_batch() -> None:
    w = torch.zeros((4, 3), dtype=torch.float32)
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.zeros((4, 3), dtype=torch.long)),
            "weights": tinker.TensorData.from_torch(w),
        },
    )
    logps = [torch.randn((4, 3), dtype=torch.float32, requires_grad=True)]
    loss, metrics = reverse_kl_custom_loss([datum], logps)
    assert loss.item() == 0.0
    assert metrics == {"sdft/reverse_kl_loss": 0.0, "sdft/reverse_kl_positions": 0.0}
    loss.backward()
    assert logps[0].grad is not None
    assert torch.equal(logps[0].grad, torch.zeros_like(logps[0]))
