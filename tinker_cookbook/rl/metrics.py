"""
Metrics and KL computation functions for RL training.

Contains functions for computing KL divergences, incorporating KL penalties,
and computing training metrics.
"""

import asyncio
import math
from typing import Any, cast

import numpy as np
import tinker
import torch

from tinker_cookbook.utils import trace
from tinker_cookbook.utils.cost_estimation import TokenUsage
from tinker_cookbook.utils.misc_utils import safezip


def _full_sequence_inputs(data_D: list[tinker.Datum]) -> list[tinker.ModelInput]:
    """Rebuild each datum's unshifted token sequence (its input plus the last target)."""
    return [
        datum.model_input.append_int(cast(int, datum.loss_fn_inputs["target_tokens"].data[-1]))
        for datum in data_D
    ]


@trace.scope
async def score_sequences(
    sampling_client: tinker.SamplingClient, sequence_inputs: list[tinker.ModelInput]
) -> tuple[list[list[float | None]], TokenUsage]:
    """Prompt logprobs of each sequence under ``sampling_client``, plus what the calls used.

    Each sequence is sent as one ``sample`` request with
    ``include_prompt_logprobs=True`` and ``max_tokens=1``: the same request
    ``compute_logprobs`` makes, but keeping the whole ``SampleResponse`` so
    the usage it reports can be counted. Requests run concurrently.

    Returns:
        The per-sequence prompt logprobs (``None`` for positions the server
        does not score, as from ``compute_logprobs``), and the usage: the
        prompt tokens split by the prefix-cache hits each response reports,
        and the tokens the requests actually returned as sampled.
    """
    responses = await asyncio.gather(
        *[
            sampling_client.sample(
                prompt=sequence_input,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
            ).coroutine()
            for sequence_input in sequence_inputs
        ]
    )
    prompt_tokens = sum(sequence_input.length for sequence_input in sequence_inputs)
    cached_tokens = sum(r.prompt_cache_hit_tokens for r in responses)
    usage = TokenUsage(
        sampled=sum(len(seq.tokens) for r in responses for seq in r.sequences),
        prefill_cached=cached_tokens,
        prefill_uncached=prompt_tokens - cached_tokens,
    )
    return [cast(list[float | None], r.prompt_logprobs) for r in responses], usage


def compute_kl_sample_train(
    data_D: list[tinker.Datum], training_logprobs_D: list[torch.Tensor]
) -> dict[str, float]:
    """Compute KL divergence metrics between sampling and training logprobs.

    Compares the logprobs from when trajectories were sampled against the current
    training logprobs to measure how much the policy has shifted. Computes both
    first-order (v1) and second-order (v2) KL estimates, as well as the sampling
    entropy. Only action tokens (where mask > 0) are included.

    Args:
        data_D (list[tinker.Datum]): List of datums, each containing ``logprobs``
            and ``mask`` tensors in ``loss_fn_inputs``.
        training_logprobs_D (list[torch.Tensor]): Per-token logprobs from the
            current training model, one tensor per datum.

    Returns:
        dict[str, float]: Dictionary with keys:
            - ``optim/kl_sample_train_v1``: Mean logprob difference (first-order KL estimate).
            - ``optim/kl_sample_train_v2``: Half mean squared logprob difference (second-order KL).
            - ``optim/sample_train_mismatch_frac``: Fraction of action tokens whose sampling
              and training logprobs differ at all. Exactly 0 when the sampler and trainer are
              bitwise matched, even where the KL estimates round to 0 but are not.
            - ``optim/sample_train_max_abs_diff``: Largest absolute logprob difference.
            - ``optim/entropy``: Estimated entropy of the sampling distribution.
    """
    total_diff = 0.0
    total_sq_diff = 0.0
    total_sampling_lp = 0.0
    mismatch_count = 0
    max_abs_diff = 0.0
    total_tokens = 0

    for datum, training_logprobs in safezip(data_D, training_logprobs_D):
        # Get logprobs from sampling
        sampling_logprobs = datum.loss_fn_inputs["logprobs"].to_torch()
        action_mask = datum.loss_fn_inputs["mask"].to_torch() > 0

        if (
            sampling_logprobs.device.type == "cpu"
            and training_logprobs.device.type == "cpu"
            and sampling_logprobs.dtype in (torch.float32, torch.float64)
            and training_logprobs.dtype in (torch.float32, torch.float64)
        ):
            s_np = sampling_logprobs.detach().numpy()
            t_np = training_logprobs.detach().numpy()
            m_np = action_mask.detach().numpy()
            n_actions = int(np.count_nonzero(m_np))
            if n_actions > 0:
                total_sampling_lp += float(np.sum(s_np, where=m_np, dtype=np.float64))
                diff = np.subtract(s_np, t_np)
                np.logical_not(m_np, out=m_np)
                diff[m_np] = 0.0
                total_diff += float(diff.sum(dtype=np.float64))
                total_sq_diff += float(np.dot(diff, diff))
                mismatch_count += int(np.count_nonzero(diff))
                np.abs(diff, out=diff)
                datum_max = float(diff.max())
                if math.isnan(datum_max) or datum_max > max_abs_diff:
                    max_abs_diff = datum_max
                total_tokens += n_actions
        else:
            n_actions = int(torch.count_nonzero(action_mask).item())
            if n_actions > 0:
                diff_t = sampling_logprobs - training_logprobs
                masked_diff = diff_t.masked_fill(~action_mask, 0.0)
                total_diff += masked_diff.sum().item()
                total_sq_diff += masked_diff.dot(masked_diff).item()
                mismatch_count += int(torch.count_nonzero(masked_diff).item())
                datum_max = masked_diff.abs().max().item()
                if math.isnan(datum_max) or datum_max > max_abs_diff:
                    max_abs_diff = datum_max
                total_sampling_lp += sampling_logprobs.masked_fill(~action_mask, 0.0).sum().item()
                total_tokens += n_actions

    assert total_tokens > 0
    kl_sample_train_v1 = total_diff / total_tokens
    kl_sample_train_v2 = 0.5 * total_sq_diff / total_tokens
    entropy_sample = -total_sampling_lp / total_tokens
    return {
        "optim/kl_sample_train_v1": kl_sample_train_v1,
        "optim/kl_sample_train_v2": kl_sample_train_v2,
        "optim/sample_train_mismatch_frac": mismatch_count / total_tokens,
        "optim/sample_train_max_abs_diff": max_abs_diff,
        "optim/entropy": entropy_sample,
    }


@trace.scope
async def compute_post_kl(
    data_D: list[tinker.Datum], post_sampling_client: tinker.SamplingClient
) -> tuple[dict[str, float], TokenUsage]:
    """Compute post-update KL divergence metrics.

    Measures how much the policy changed after a training update by computing
    logprobs on the same sequences using a post-update sampling client and
    comparing them against the original sampling logprobs. Reconstructs the
    full token sequence from the shifted inputs and targets before computing
    logprobs.

    Args:
        data_D (list[tinker.Datum]): List of datums containing the original
            sampling logprobs, target tokens, and action masks in
            ``loss_fn_inputs``.
        post_sampling_client (tinker.SamplingClient): A sampling client loaded
            with the post-update model weights.

    Returns:
        tuple[dict[str, float], TokenUsage]: Dictionary with keys:
            - ``kl_pre_post_v1``: Mean logprob difference (first-order KL estimate).
            - ``kl_pre_post_v2``: Half mean squared logprob difference (second-order KL).

            and the usage of the scoring calls, from :func:`score_sequences`.
    """
    # Compute logprobs at all data items
    # This is a bit ugly, but we first reconstruct the original sequence from before we did the
    # shifting to get the inputs and targets.
    new_logprobs_D, usage = await score_sequences(
        post_sampling_client, _full_sequence_inputs(data_D)
    )

    prev_logprobs_D = [datum.loss_fn_inputs["logprobs"].to_torch() for datum in data_D]
    action_masks = [datum.loss_fn_inputs["mask"].to_torch() > 0 for datum in data_D]
    flat_diffs = [
        (prev_logprobs - torch.tensor(new_logprobs[1:]))[action_mask]
        for new_logprobs, prev_logprobs, action_mask in safezip(
            new_logprobs_D, prev_logprobs_D, action_masks
        )
    ]
    flat_diffs = torch.cat(flat_diffs)
    kl_post_v1 = flat_diffs.mean().item()
    kl_post_v2 = 0.5 * (flat_diffs**2).mean().item()

    return {"kl_pre_post_v1": kl_post_v1, "kl_pre_post_v2": kl_post_v2}, usage


@trace.scope
async def incorporate_kl_penalty(
    data_D: list[tinker.Datum],
    base_sampling_client: tinker.SamplingClient,
    kl_penalty_coef: float,
    kl_discount_factor: float,
) -> tuple[dict[str, float], TokenUsage]:
    """Compute KL penalty against the base model and adjust advantages in-place.

    Computes the per-token logprob difference between the sampling policy and
    the base model, then adjusts each datum's advantages by adding a KL penalty
    term: ``kl_penalty_coef * (avg_kl - per_token_kl)``. When
    ``kl_discount_factor > 0``, the KL penalty is transformed into discounted
    future sums before being added to advantages.

    The KL direction is ``logp_sampled - logp_base``, so ``avg_kl`` represents
    ``-KL[current || base]`` in expectation.

    Args:
        data_D (list[tinker.Datum]): List of datums whose ``advantages`` in
            ``loss_fn_inputs`` will be modified in-place. Must also contain
            ``logprobs``, ``mask``, and ``target_tokens``.
        base_sampling_client (tinker.SamplingClient): A sampling client loaded
            with the base (reference) model weights.
        kl_penalty_coef (float): Coefficient scaling the KL penalty added to
            advantages. Higher values regularize more strongly toward the base
            model.
        kl_discount_factor (float): Discount factor for computing discounted
            future sums of the KL penalty. Set to 0 to disable discounting.

    Returns:
        tuple[dict[str, float], TokenUsage]: Dictionary with key
            ``kl_policy_base`` containing the mean logprob difference between
            the sampling policy and base model (averaged over action tokens),
            and the usage of the scoring calls, from :func:`score_sequences`.
    """
    # Compute logprobs at all data items
    base_logprobs_D, usage = await score_sequences(
        base_sampling_client, _full_sequence_inputs(data_D)
    )
    # compute the logprob differences, zeroed out when the mask == 0
    sampled_logprobs_D = [datum.loss_fn_inputs["logprobs"].to_torch() for datum in data_D]
    float_masks = [datum.loss_fn_inputs["mask"].to_torch().float() for datum in data_D]
    logprob_diffs = [
        (sampled_logprobs - torch.tensor(base_logprobs[1:])) * mask
        for base_logprobs, sampled_logprobs, mask in safezip(
            base_logprobs_D, sampled_logprobs_D, float_masks
        )
    ]
    avg_logp_diff = sum([diff.sum() for diff in logprob_diffs]) / sum(
        [mask.sum() for mask in float_masks]
    )
    for i, datum in enumerate(data_D):
        kl_advantages = kl_penalty_coef * float_masks[i] * (avg_logp_diff - logprob_diffs[i])
        if kl_discount_factor > 0:
            kl_advantages = discounted_future_sum_vectorized(kl_advantages, kl_discount_factor)
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_torch(
            datum.loss_fn_inputs["advantages"].to_torch() + kl_advantages
        )

    return {"kl_policy_base": float(avg_logp_diff)}, usage


def discounted_future_sum_vectorized(x: torch.Tensor, gamma: float) -> torch.Tensor:
    """Compute discounted sum of future values for each position.

    For position i, computes: ``sum_{k=0}^{T-1-i} gamma^k * x[i+k]``.
    Uses ``flip -> cumsum -> flip`` for ``gamma == 1.0`` and an exact
    ``O(T log T)`` Hillis-Steele doubling scan for ``0 < gamma < 1``, avoiding
    per-token Python kernel launches and avoiding any division by ``gamma^k``.

    Args:
        x (torch.Tensor): 1D tensor of values.
        gamma (float): Discount factor in [0, 1].

    Returns:
        torch.Tensor: 1D tensor of the same shape as ``x``, where each element
            is the discounted sum of current and future values.
    """
    n = x.numel()
    if n <= 1 or gamma == 0.0:
        return x.clone()
    if gamma == 1.0:
        if x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64):
            arr = x.detach().numpy()
            return torch.from_numpy(np.cumsum(arr[::-1])[::-1].copy())
        return x.flip(0).cumsum(0).flip(0)

    if x.device.type == "cpu" and x.dtype in (torch.float32, torch.float64):
        arr = x.detach().numpy().copy()
        tmp = np.empty_like(arr)
        dt = arr.dtype.type
        g = gamma
        step = 1
        while step < n:
            out_len = n - step
            t_view = tmp[:out_len]
            np.multiply(arr[step:], dt(g), out=t_view)
            arr[:out_len] += t_view
            g *= g
            step <<= 1
        return torch.from_numpy(arr)

    y = x.clone()
    tmp = torch.empty_like(x)
    g = gamma
    step = 1
    while step < n:
        out_len = n - step
        t_view = tmp[:out_len]
        torch.mul(y[step:], g, out=t_view)
        y[:out_len].add_(t_view)
        g *= g
        step <<= 1
    return y


def compute_sampling_client_metrics(
    wrapped_trajectory_groups: list[Any],  # WrappedTrajectoryGroup
) -> dict[str, Any]:
    """Compute metrics about sampling clients used to generate trajectory groups.

    Aggregates statistics about which training step each sampling client was at
    when trajectories were generated, and how long sampling took. Useful for
    monitoring staleness of rollout data in asynchronous training.

    Args:
        wrapped_trajectory_groups (list[Any]): List of WrappedTrajectoryGroup
            objects, each having a ``sampling_client_step`` attribute and a
            ``metrics`` dict containing ``time/trajectory_group_worker_loop/total``.

    Returns:
        dict[str, Any]: Dictionary with keys:
            - ``sampling_client/step_max``: Maximum training step across sampling clients.
            - ``sampling_client/step_min``: Minimum training step across sampling clients.
            - ``sampling_client/step_mean``: Mean training step across sampling clients.
            - ``time/sampling_time_max``: Maximum sampling time across groups.
            - ``time/sampling_time_min``: Minimum sampling time across groups.
            - ``time/sampling_time_mean``: Mean sampling time across groups.
    """
    if not wrapped_trajectory_groups:
        return {}
    sampling_client_steps = [
        wrapped_trajectory_group.sampling_client_step
        for wrapped_trajectory_group in wrapped_trajectory_groups
    ]
    sample_times = [
        wrapped_trajectory_group.metrics["time/trajectory_group_worker_loop/total"]
        for wrapped_trajectory_group in wrapped_trajectory_groups
    ]
    metrics = {}
    metrics["sampling_client/step_max"] = max(sampling_client_steps)
    metrics["sampling_client/step_min"] = min(sampling_client_steps)
    metrics["sampling_client/step_mean"] = sum(sampling_client_steps) / len(sampling_client_steps)
    metrics["time/sampling_time_max"] = max(sample_times)
    metrics["time/sampling_time_min"] = min(sample_times)
    metrics["time/sampling_time_mean"] = sum(sample_times) / len(sample_times)
    return metrics
