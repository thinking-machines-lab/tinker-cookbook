"""Tests for streaming KL sample-train metrics and vectorized discounted future sums."""

from __future__ import annotations

import math

import pytest
import tinker
import torch

from tinker_cookbook.rl.metrics import (
    compute_kl_sample_train,
    discounted_future_sum_vectorized,
)


def _reference_discounted_future_sum(x: torch.Tensor, gamma: float) -> torch.Tensor:
    result = torch.empty_like(x)
    running = torch.zeros(1, dtype=x.dtype, device=x.device)
    for t in range(len(x) - 1, -1, -1):
        running = x[t] + gamma * running
        result[t] = running
    return result


def _reference_kl_sample_train(
    data_D: list[tinker.Datum], training_logprobs_D: list[torch.Tensor]
) -> dict[str, float]:
    all_diffs: list[torch.Tensor] = []
    all_sampling_logprobs: list[torch.Tensor] = []
    for datum, training_logprobs in zip(data_D, training_logprobs_D, strict=True):
        sampling_logprobs = datum.loss_fn_inputs["logprobs"].to_torch()
        action_mask = datum.loss_fn_inputs["mask"].to_torch() > 0
        s_act = sampling_logprobs[action_mask]
        t_act = training_logprobs[action_mask]
        if len(s_act) > 0:
            all_diffs.append(s_act - t_act)
            all_sampling_logprobs.append(s_act)
    assert all_diffs
    flat_diffs = torch.cat(all_diffs)
    flat_sampling_logprobs = torch.cat(all_sampling_logprobs)
    return {
        "optim/kl_sample_train_v1": flat_diffs.mean().item(),
        "optim/kl_sample_train_v2": 0.5 * (flat_diffs**2).mean().item(),
        "optim/sample_train_mismatch_frac": (flat_diffs != 0).float().mean().item(),
        "optim/sample_train_max_abs_diff": flat_diffs.abs().max().item(),
        "optim/entropy": -flat_sampling_logprobs.mean().item(),
    }


def _make_datum(sampling_logprobs: torch.Tensor, mask: torch.Tensor) -> tinker.Datum:
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(
                torch.ones(len(sampling_logprobs), dtype=torch.int64)
            ),
            "logprobs": tinker.TensorData.from_torch(sampling_logprobs),
            "mask": tinker.TensorData.from_torch(mask),
        },
    )


class TestDiscountedFutureSumVectorized:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("length", [0, 1, 2, 3, 7, 15, 16, 17, 63, 64, 65, 255, 1000, 4097])
    @pytest.mark.parametrize("gamma", [0.0, 1e-4, 0.1, 0.5, 0.9, 0.99, 0.9999, 1.0])
    def test_matches_sequential_recurrence_across_lengths_and_gammas(
        self, dtype: torch.dtype, length: int, gamma: float
    ):
        torch.manual_seed(length + int(gamma * 10000))
        x = torch.randn(length, dtype=dtype)
        x_orig = x.clone()
        got = discounted_future_sum_vectorized(x, gamma)
        ref = _reference_discounted_future_sum(x, gamma)

        assert torch.equal(x, x_orig)
        assert got.dtype == dtype
        assert got.shape == x.shape
        if length == 0:
            return
        rtol = 1e-4 if dtype == torch.float32 else 1e-11
        max_ref = ref.abs().max().item()
        max_err = (got - ref).abs().max().item()
        assert max_err <= rtol * max(max_ref, 1.0)

    def test_bfloat16_non_contiguous_and_does_not_alias_input(self):
        x = torch.randn(129, dtype=torch.float32)[::2]
        assert not x.is_contiguous()
        got = discounted_future_sum_vectorized(x, 0.9)
        ref = _reference_discounted_future_sum(x, 0.9)
        assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)

        x_bf16 = torch.randn(64, dtype=torch.bfloat16)
        got_bf16 = discounted_future_sum_vectorized(x_bf16, 0.95)
        ref_bf16 = _reference_discounted_future_sum(x_bf16, 0.95)
        assert got_bf16.dtype == torch.bfloat16
        assert torch.allclose(got_bf16, ref_bf16, rtol=2e-2, atol=2e-2)

        x_one = torch.tensor([3.5], dtype=torch.float32)
        out_one = discounted_future_sum_vectorized(x_one, 0.9)
        assert torch.equal(out_one, x_one)
        out_one[0] = -1.0
        assert x_one[0].item() == 3.5


class TestComputeKlSampleTrain:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
    def test_matches_reference_with_masked_nan_and_empty_action_datums(self, dtype: torch.dtype):
        torch.manual_seed(7)
        data_D: list[tinker.Datum] = []
        train_lps: list[torch.Tensor] = []

        for i in range(6):
            seq_len = 32 + i * 7
            s_lp = (torch.randn(seq_len, dtype=torch.float32) * 0.4 - 1.0).to(dtype)
            shift = (torch.randn(seq_len, dtype=torch.float32) * 0.05).to(dtype)
            shift[::4] = 0.0  # exact matches for mismatch_frac check
            t_lp = s_lp + shift

            mask = torch.zeros(seq_len, dtype=torch.float32)
            if i == 2:
                # Datum with zero action tokens should be skipped cleanly
                pass
            else:
                mask[seq_len // 3 :] = 1.0
                # Masked-out NaN/inf prompt tokens must not poison metrics
                s_lp[0] = float("nan")
                t_lp[0] = float("inf")

            data_D.append(_make_datum(s_lp, mask))
            train_lps.append(t_lp)

        got = compute_kl_sample_train(data_D, train_lps)
        ref = _reference_kl_sample_train(data_D, train_lps)

        tol = 1e-5 if dtype != torch.bfloat16 else 2e-2
        assert set(got.keys()) == set(ref.keys())
        for k in ref:
            assert math.isclose(got[k], ref[k], rel_tol=tol, abs_tol=tol), (
                f"{k}: {got[k]} vs {ref[k]}"
            )

    def test_exact_bitwise_match_gives_zero_kl_and_zero_mismatch(self):
        s_lp = torch.tensor([-0.5, -1.2, -2.3, -0.8], dtype=torch.float32)
        mask = torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        got = compute_kl_sample_train([_make_datum(s_lp, mask)], [s_lp.clone()])
        assert got["optim/kl_sample_train_v1"] == 0.0
        assert got["optim/kl_sample_train_v2"] == 0.0
        assert got["optim/sample_train_mismatch_frac"] == 0.0
        assert got["optim/sample_train_max_abs_diff"] == 0.0
        assert math.isclose(got["optim/entropy"], 4.3 / 3.0, rel_tol=1e-6)

    def test_nan_on_action_token_propagates_to_max_abs_diff(self):
        s_lp = torch.tensor([float("nan"), -1.0], dtype=torch.float32)
        t_lp = torch.tensor([-1.0, -1.0], dtype=torch.float32)
        mask = torch.tensor([1.0, 1.0], dtype=torch.float32)
        got = compute_kl_sample_train([_make_datum(s_lp, mask)], [t_lp])
        assert math.isnan(got["optim/kl_sample_train_v1"])
        assert math.isnan(got["optim/kl_sample_train_v2"])
        assert math.isnan(got["optim/sample_train_max_abs_diff"])
        assert got["optim/sample_train_mismatch_frac"] == 0.5

    def test_no_action_tokens_raises_assertion_error(self):
        s_lp = torch.tensor([-1.0, -2.0], dtype=torch.float32)
        mask = torch.zeros(2, dtype=torch.float32)
        with pytest.raises(AssertionError):
            compute_kl_sample_train([_make_datum(s_lp, mask)], [s_lp.clone()])
