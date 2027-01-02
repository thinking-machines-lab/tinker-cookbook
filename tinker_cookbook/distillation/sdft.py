"""
Self-Distillation Fine-Tuning (SDFT).

Implements the SDFT algorithm from
`"Self-Distillation Enables Continual Learning" <https://arxiv.org/abs/2601.19897>`_
(Shenfeld et al., 2026). SDFT is an on-policy distillation method that learns new
skills from demonstrations while preserving prior capabilities.

**How it works:** A teacher model (frozen base weights) sees the question **and** a
golden answer as an in-context demonstration. The student sees only the question and
generates completions on-policy. The teacher's top-K token distribution at each
position is recovered via Tinker's ``topk_prompt_logprobs`` API and used as soft
targets for ``cross_entropy`` loss — approximating the paper's full-vocabulary
forward KL divergence.

Two distillation modes are supported (controlled by :class:`Config` ``.topk``):

- **Top-K distillation** (``topk > 0``, default): Recovers the teacher's top-K
  token distribution and trains with ``cross_entropy``. Validated to match
  full-vocabulary KL on the
  `reference implementation <https://github.com/idanshen/Self-Distillation>`_.

- **Per-token importance sampling** (``topk = 0``): Single-sample approximation
  using ``advantage = teacher_lp - student_lp`` with ``importance_sampling`` loss.

Example usage::

    # SDFT with top-K=20 distillation on tool-use data
    python -m tinker_cookbook.recipes.sdft.train \\
        model_name=Qwen/Qwen3.6-35B-A3B \\
        dataset=toolalpaca \\
        toolalpaca_data_path=~/Self-Distillation/data/tooluse_data/train_data \\
        groups_per_batch=128 \\
        learning_rate=5e-4 \\
        topk=20 \\
        lora_rank=64

See the `recipe README <https://github.com/thinking-machines-lab/tinker-cookbook/tree/main/tinker_cookbook/recipes/sdft>`_
for full setup instructions and continual learning results. For background on the
loss functions used, see the `Tinker loss docs <https://tinker-docs.thinkingmachines.ai/tinker/losses>`_.
"""

import asyncio
import itertools
import logging
import operator
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

import chz
import numpy as np
import tinker
import torch
from tinker.types import LossFnType
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Renderer

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.display import colorize_example
from tinker_cookbook.eval.evaluators import SamplingClientEvaluator, SamplingClientEvaluatorBuilder
from tinker_cookbook.messages import Message
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
)
from tinker_cookbook.rl.metric_util import RLTestSetEvaluator, compute_trajectory_metrics
from tinker_cookbook.rl.rollouts import do_group_rollout_and_filter_constant_reward
from tinker_cookbook.rl.train import (
    save_checkpoint_and_get_sampling_client,
    train_step,
)
from tinker_cookbook.rl.types import (
    EnvGroupBuilder,
    RLDataset,
    TrajectoryGroup,
)
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_cookbook.utils import ml_log, trace
from tinker_cookbook.utils.git_rev import recipe_user_metadata
from tinker_cookbook.utils.misc_utils import split_list
from tinker_cookbook.utils.session_naming import resolve_session_display_name

logger = logging.getLogger(__name__)

DEFAULT_DEMO_TEMPLATE = (
    "{question}\n\n"
    "This is an example for a response to the question:\n"
    "{golden_answer}\n\n"
    "Now answer with a response of your own, including the thinking process."
)


@runtime_checkable
class SDFTBatchProvider(Protocol):
    """Protocol for SDFT datasets that return builders alongside golden answers."""

    def get_batch(self, index: int) -> tuple[Sequence[EnvGroupBuilder], list[str], list[str]]:
        """Return (env_group_builders, questions, golden_answers) for a batch.

        Each list has the same length (one per problem in the batch).
        """
        ...

    def __len__(self) -> int: ...


def build_sdft_teacher_prompt(
    question: str,
    golden_answer: str,
    renderer: Renderer,
    system_prompt: str | None = None,
    demo_template: str = DEFAULT_DEMO_TEMPLATE,
) -> tinker.ModelInput:
    """Build teacher ModelInput with golden answer as an in-context demonstration.

    The teacher prompt presents the question alongside the golden answer so the
    model can attend to the demonstration when scoring student completions.

    Returns a ModelInput suitable for appending student completion tokens and
    computing logprobs via a SamplingClient.
    """
    teacher_content = demo_template.format(question=question, golden_answer=golden_answer)
    messages: list[Message] = []
    if system_prompt:
        msg: Message = {"role": "system", "content": system_prompt}  # type: ignore[typeddict-item]
        messages.append(msg)
    user_msg: Message = {"role": "user", "content": teacher_content}  # type: ignore[typeddict-item]
    messages.append(user_msg)
    spans, _ = renderer.render_for_completion(tinker_messages_to_message_list(messages))
    model_input = tml_tinker.token_spans_to_tinker_model_input(spans)
    return model_input


def _extract_completion_tokens(
    datum: tinker.Datum,
    teacher_prompt: tinker.ModelInput,
    max_context_length: int,
) -> tuple[list[int], int, int, bool]:
    """Extract student completion tokens and compute teacher prompt length.

    Returns (completion_tokens, teacher_prompt_len, completion_start_in_student, was_truncated).
    completion_tokens may be empty if there are no completion tokens or context overflows.
    """
    mask_np = datum.loss_fn_inputs["mask"].to_numpy()
    nonzero_indices = np.flatnonzero(mask_np > 0)
    teacher_prompt_len = teacher_prompt.length

    if nonzero_indices.size == 0:
        return [], teacher_prompt_len, 0, False

    # Reconstruct full student sequence (model_input is left-shifted, missing last target)
    student_full_tokens = datum.model_input.to_ints()
    student_full_tokens.append(cast(int, datum.loss_fn_inputs["target_tokens"].data[-1]))
    # Completion starts at first mask position + 1 (target is left-shifted)
    completion_start = int(nonzero_indices[0]) + 1
    completion_tokens = student_full_tokens[completion_start:]

    available = max_context_length - teacher_prompt_len
    truncated = False
    if available <= 0:
        return [], teacher_prompt_len, completion_start, True
    if len(completion_tokens) > available:
        completion_tokens = completion_tokens[:available]
        truncated = True

    return completion_tokens, teacher_prompt_len, completion_start, truncated


def _build_teacher_forced_sequence(
    teacher_prompt: tinker.ModelInput,
    completion_tokens: list[int],
) -> tinker.ModelInput:
    """Append completion tokens to teacher prompt to form the teacher-forced sequence."""
    if not completion_tokens:
        return teacher_prompt
    return tinker.ModelInput(
        chunks=[*teacher_prompt.chunks, tinker.EncodedTextChunk(tokens=list(completion_tokens))]
    )


def _completion_positions(mask: torch.Tensor, completion_len: int) -> list[tuple[int, int]]:
    """Return student loss indices and their offsets in the retained teacher suffix."""
    indices = np.flatnonzero(np.asarray(mask) > 0)
    if indices.size == 0:
        return []
    first_index = int(indices[0])
    limit = first_index + completion_len
    retained = indices[indices < limit]
    offsets = retained - first_index
    return list(zip(retained.tolist(), offsets.tolist(), strict=True))


def _retained_position_arrays(
    mask_np: np.ndarray, completion_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(student_positions, teacher_offsets)`` arrays for retained completion positions."""
    indices = np.flatnonzero(mask_np > 0)
    if indices.size == 0 or completion_len <= 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty
    first_index = int(indices[0])
    retained = indices[indices < first_index + completion_len]
    return retained, retained - first_index


_ITEMGETTER_0 = operator.itemgetter(0)
_ITEMGETTER_1 = operator.itemgetter(1)
_TOPK_BATCH_CHUNK = 4


def _renormalize_topk_datum(
    datum: tinker.Datum,
    mask_np: np.ndarray,
    completion_len: int,
    teacher_prompt_len: int,
    topk_all: Sequence[Sequence[tuple[int, float]] | None] | None,
    topk: int,
    vocab_size: int | None,
    skip_first_n_tokens: int,
) -> tuple[np.ndarray, np.ndarray, int, int, float]:
    """Build ``(target_tokens_NK, weights_NK, total_unskipped, active_count, entropy)`` for one datum.

    Uses a vectorized batched path across all active completion positions of the
    datum instead of per-token PyTorch tensor creation.
    """
    N = datum.model_input.length
    target_tokens_NK = np.zeros((N, topk), dtype=np.int64)
    weights_NK = np.zeros((N, topk), dtype=np.float32)
    if topk <= 0:
        return target_tokens_NK, weights_NK, 0, 0, 0.0

    student_pos_arr, teacher_offset_arr = _retained_position_arrays(mask_np, completion_len)
    total_unskipped = int(student_pos_arr.size)
    if total_unskipped == 0 or topk_all is None or skip_first_n_tokens >= total_unskipped:
        return target_tokens_NK, weights_NK, total_unskipped, 0, 0.0

    cand_student = student_pos_arr[skip_first_n_tokens:]
    cand_teacher_offset = teacher_offset_arr[skip_first_n_tokens:]
    available_teacher_rows = len(topk_all) - teacher_prompt_len
    if available_teacher_rows <= 0:
        return target_tokens_NK, weights_NK, total_unskipped, 0, 0.0

    valid_count = int(np.searchsorted(cand_teacher_offset, available_teacher_rows, side="left"))
    if valid_count == 0:
        return target_tokens_NK, weights_NK, total_unskipped, 0, 0.0

    cand_student_list = cand_student[:valid_count].tolist()
    cand_teacher_list = (teacher_prompt_len + cand_teacher_offset[:valid_count]).tolist()
    max_valid_rows = valid_count

    # Fast path: all candidate rows have full top-K entries and no vocab filtering needed.
    rows_list: list[list[tuple[int, float]]] = []
    valid_student_pos: list[int] = []
    uniform_full = True
    for s_pos, t_pos in zip(cand_student_list, cand_teacher_list, strict=True):
        entries = topk_all[t_pos]
        if entries is None:
            uniform_full = False
            break
        n_entries = len(entries)
        if n_entries != topk:
            if n_entries < topk:
                uniform_full = False
                break
            entries = entries[:topk]
        rows_list.append(entries)
        valid_student_pos.append(s_pos)

    if uniform_full and rows_list:
        n_rows = len(rows_list)
        tok_MK = np.fromiter(
            map(_ITEMGETTER_0, itertools.chain.from_iterable(rows_list)),
            dtype=np.int64,
            count=n_rows * topk,
        ).reshape(n_rows, topk)
        if vocab_size is None or int(tok_MK.max()) < vocab_size:
            lp_MK = torch.from_numpy(
                np.fromiter(
                    map(_ITEMGETTER_1, itertools.chain.from_iterable(rows_list)),
                    dtype=np.float32,
                    count=n_rows * topk,
                ).reshape(n_rows, topk)
            )
            log_renorm_MK = torch.log_softmax(lp_MK, dim=1)
            probs_MK = log_renorm_MK.exp()
            entropy = -(probs_MK * log_renorm_MK).sum().item()
            v_arr = np.asarray(valid_student_pos, dtype=np.intp)
            target_tokens_NK[v_arr] = tok_MK
            weights_NK[v_arr] = probs_MK.numpy()
            return target_tokens_NK, weights_NK, total_unskipped, n_rows, entropy

    # General vectorized path (handles None rows, short rows, and vocab_size filtering).
    tok_buf = np.zeros((max_valid_rows, topk), dtype=np.int64)
    lp_buf = np.full((max_valid_rows, topk), -np.inf, dtype=np.float32)
    fallback_pos: list[int] = []
    row_count = 0
    for s_pos, t_pos in zip(cand_student_list, cand_teacher_list, strict=True):
        entries = topk_all[t_pos]
        if entries is None:
            continue
        sub = entries[:topk]
        if vocab_size is None:
            k_actual = len(sub)
            if k_actual == 0:
                continue
            for j, (tok_id, lp) in enumerate(sub):
                tok_buf[row_count, j] = tok_id
                lp_buf[row_count, j] = lp
        else:
            k_actual = 0
            for tok_id, lp in sub:
                if tok_id < vocab_size:
                    tok_buf[row_count, k_actual] = tok_id
                    lp_buf[row_count, k_actual] = lp
                    k_actual += 1
            if k_actual == 0:
                continue
        fallback_pos.append(s_pos)
        row_count += 1

    if row_count == 0:
        return target_tokens_NK, weights_NK, total_unskipped, 0, 0.0

    lp_t = torch.from_numpy(lp_buf[:row_count])
    log_renorm = torch.log_softmax(lp_t, dim=-1)
    probs = log_renorm.exp()
    safe_log_renorm = torch.where(probs > 0, log_renorm, 0.0)
    entropy = -(probs * safe_log_renorm).sum().item()

    v_arr = np.asarray(fallback_pos, dtype=np.intp)
    target_tokens_NK[v_arr] = tok_buf[:row_count]
    weights_NK[v_arr] = probs.numpy()
    return target_tokens_NK, weights_NK, total_unskipped, row_count, entropy


async def _fetch_teacher_topk_responses(
    data_D: list[tinker.Datum],
    metadata_D: list[dict[str, int]],
    teacher_client: tinker.SamplingClient,
    teacher_prompts_P: list[tinker.ModelInput],
    topk: int,
    max_context_length: int,
) -> tuple[list[Any], list[int], list[int], list[np.ndarray], int]:
    """Build teacher-forced sequences and fetch top-K prompt logprobs in parallel."""
    teacher_forced_sequences_D: list[tinker.ModelInput] = []
    teacher_prompt_lengths_D: list[int] = []
    completion_lengths_D: list[int] = []
    masks_D: list[np.ndarray] = []
    truncated_count = 0

    for i, datum in enumerate(data_D):
        group_idx = metadata_D[i]["group_idx"]
        teacher_prompt = teacher_prompts_P[group_idx]
        mask_np = datum.loss_fn_inputs["mask"].to_numpy()

        completion_tokens, teacher_prompt_len, _, was_truncated = _extract_completion_tokens(
            datum, teacher_prompt, max_context_length
        )
        if was_truncated:
            truncated_count += 1

        masks_D.append(mask_np)
        teacher_prompt_lengths_D.append(teacher_prompt_len)
        if not completion_tokens:
            teacher_forced_sequences_D.append(teacher_prompt)
            completion_lengths_D.append(0)
            continue

        teacher_forced = _build_teacher_forced_sequence(teacher_prompt, completion_tokens)
        teacher_forced_sequences_D.append(teacher_forced)
        completion_lengths_D.append(len(completion_tokens))

    topk_responses_D = await asyncio.gather(
        *[
            teacher_client.sample(
                prompt=teacher_forced,
                num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1),
                include_prompt_logprobs=True,
                topk_prompt_logprobs=topk,
            ).coroutine()
            for teacher_forced in teacher_forced_sequences_D
        ]
    )
    return (
        topk_responses_D,
        teacher_prompt_lengths_D,
        completion_lengths_D,
        masks_D,
        truncated_count,
    )


@trace.scope
async def compute_sdft_advantages(
    data_D: list[tinker.Datum],
    metadata_D: list[dict[str, int]],
    teacher_client: tinker.SamplingClient,
    teacher_prompts_P: list[tinker.ModelInput],
    max_context_length: int = 32768,
) -> dict[str, float]:
    """Replace advantages with teacher_lp - student_lp (per-token).

    For each datum, builds the full teacher sequence (teacher_prompt + completion
    tokens), computes teacher logprobs, and sets advantages to the per-token
    difference between teacher and student logprobs.

    Modifies data_D in-place (replaces the ``advantages`` field).

    Args:
        data_D: List of datums from rollout. Must have ``logprobs`` and ``mask``
            fields in ``loss_fn_inputs``.
        metadata_D: Per-datum metadata with ``group_idx`` mapping to teacher_prompts_P.
        teacher_client: SamplingClient for the teacher model.
        teacher_prompts_P: Per-problem teacher prompts (one per group in the batch).
        max_context_length: Maximum context for teacher logprob computation.
            Completion tokens are truncated if teacher_prompt + completion exceeds this.
    """
    teacher_full_sequences_D: list[tinker.ModelInput] = []
    teacher_prompt_lengths_D: list[int] = []
    completion_lengths_D: list[int] = []
    masks_D: list[np.ndarray] = []
    retained_positions_D: list[tuple[np.ndarray, np.ndarray]] = []
    truncated_count = 0

    for i, datum in enumerate(data_D):
        group_idx = metadata_D[i]["group_idx"]
        teacher_prompt = teacher_prompts_P[group_idx]
        mask_np = datum.loss_fn_inputs["mask"].to_numpy()
        masks_D.append(mask_np)

        completion_tokens, teacher_prompt_len, _, was_truncated = _extract_completion_tokens(
            datum, teacher_prompt, max_context_length
        )
        if was_truncated:
            truncated_count += 1

        completion_len = len(completion_tokens)
        teacher_prompt_lengths_D.append(teacher_prompt_len)
        completion_lengths_D.append(completion_len)
        retained_positions_D.append(_retained_position_arrays(mask_np, completion_len))

        if not completion_tokens:
            teacher_full_sequences_D.append(teacher_prompt)
            continue

        teacher_full = _build_teacher_forced_sequence(teacher_prompt, completion_tokens)
        teacher_full_sequences_D.append(teacher_full)

    # Compute teacher logprobs in parallel
    teacher_logprobs_D = await asyncio.gather(
        *[
            teacher_client.compute_logprobs(teacher_full).coroutine()
            for teacher_full in teacher_full_sequences_D
        ]
    )

    # Replace advantages with teacher_lp - student_lp (vectorized per datum)
    total_advantage_sum = 0.0
    total_mask_sum = 0.0
    total_teacher_lp_sum = 0.0
    total_student_lp_sum = 0.0

    for i, datum in enumerate(data_D):
        completion_len = completion_lengths_D[i]
        if completion_len == 0:
            continue

        mask_np = masks_D[i]
        student_lp_np = datum.loss_fn_inputs["logprobs"].to_numpy()
        teacher_prompt_len = teacher_prompt_lengths_D[i]

        raw_slice = teacher_logprobs_D[i][teacher_prompt_len : teacher_prompt_len + completion_len]
        if None not in raw_slice:
            teacher_lp_arr = np.asarray(raw_slice, dtype=np.float32)
        else:
            teacher_lp_arr = np.fromiter(
                (0.0 if lp is None else lp for lp in raw_slice),
                dtype=np.float32,
                count=len(raw_slice),
            )

        new_advantages = np.zeros(mask_np.shape[0], dtype=np.float32)
        student_pos_arr, teacher_offset_arr = retained_positions_D[i]
        valid_len = int(np.searchsorted(teacher_offset_arr, teacher_lp_arr.size, side="left"))

        if valid_len > 0:
            s_pos = student_pos_arr[:valid_len]
            t_off = teacher_offset_arr[:valid_len]
            t_vals = teacher_lp_arr[t_off]
            adv_vals = t_vals - student_lp_np[s_pos]
            new_advantages[s_pos] = adv_vals
            total_advantage_sum += float(np.dot(adv_vals, mask_np[s_pos]))
            total_teacher_lp_sum += float(t_vals.sum(dtype=np.float64))
            total_student_lp_sum += float(student_lp_np[s_pos].sum(dtype=np.float64))

        total_mask_sum += float(mask_np.sum(dtype=np.float64))
        datum.loss_fn_inputs["advantages"] = tinker.TensorData.from_numpy(new_advantages)

    metrics: dict[str, float] = {}
    if total_mask_sum > 0:
        metrics["sdft/mean_advantage"] = total_advantage_sum / total_mask_sum
        metrics["sdft/mean_teacher_lp"] = total_teacher_lp_sum / total_mask_sum
        metrics["sdft/mean_student_lp"] = total_student_lp_sum / total_mask_sum
    metrics["sdft/teacher_truncated_count"] = float(truncated_count)
    metrics["sdft/num_datums"] = float(len(data_D))

    return metrics


def _build_topk_datums_from_responses(
    data_D: list[tinker.Datum],
    topk_responses_D: Sequence[Any],
    teacher_prompt_lengths_D: list[int],
    completion_lengths_D: list[int],
    masks_D: list[np.ndarray],
    truncated_count: int,
    topk: int,
    vocab_size: int | None,
    skip_first_n_tokens: int,
    metric_count_key: str,
    count_unskipped: bool,
) -> tuple[list[tinker.Datum], dict[str, float]]:
    """Renormalize teacher top-K responses across the batch and assemble datums.

    Uses a batched pure-NumPy fast path when all active candidate rows for a
    datum have full top-K entries (avoiding per-token PyTorch tensor allocations
    and CPU OpenMP thread-pool contention), falling back per datum to
    :func:`_renormalize_topk_datum` for ``None``/short rows or vocab filtering.
    """
    n_datums = len(data_D)
    targets_list: list[np.ndarray | None] = [None] * n_datums
    weights_list: list[np.ndarray | None] = [None] * n_datums
    total_unskipped = 0.0
    total_active = 0.0
    total_teacher_entropy = 0.0

    fast_items: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for i, datum in enumerate(data_D):
        completion_len = completion_lengths_D[i]
        topk_all = topk_responses_D[i].topk_prompt_logprobs
        if topk > 0 and completion_len > 0 and topk_all is not None:
            student_pos_arr, teacher_offset_arr = _retained_position_arrays(
                masks_D[i], completion_len
            )
            n_retained = int(student_pos_arr.size)
            if n_retained > 0 and skip_first_n_tokens < n_retained:
                cand_student = student_pos_arr[skip_first_n_tokens:]
                cand_teacher_offset = teacher_offset_arr[skip_first_n_tokens:]
                available_teacher_rows = len(topk_all) - teacher_prompt_lengths_D[i]
                if available_teacher_rows > 0:
                    valid_count = int(
                        np.searchsorted(cand_teacher_offset, available_teacher_rows, side="left")
                    )
                    if valid_count > 0:
                        cand_student = cand_student[:valid_count]
                        cand_teacher = (
                            teacher_prompt_lengths_D[i] + cand_teacher_offset[:valid_count]
                        )
                        rows_list = [topk_all[t_pos] for t_pos in cand_teacher.tolist()]
                        if all(r is not None and len(r) == topk for r in rows_list):
                            tok_MK = np.fromiter(
                                map(_ITEMGETTER_0, itertools.chain.from_iterable(rows_list)),
                                dtype=np.int64,
                                count=valid_count * topk,
                            ).reshape(valid_count, topk)
                            if vocab_size is None or int(tok_MK.max()) < vocab_size:
                                lp_MK = np.fromiter(
                                    map(_ITEMGETTER_1, itertools.chain.from_iterable(rows_list)),
                                    dtype=np.float32,
                                    count=valid_count * topk,
                                ).reshape(valid_count, topk)
                                total_unskipped += n_retained
                                total_active += valid_count
                                fast_items.append((i, cand_student, tok_MK, lp_MK))
                                continue

        target_tokens_NK, weights_NK, unskipped, active_count, entropy = _renormalize_topk_datum(
            datum=datum,
            mask_np=masks_D[i],
            completion_len=completion_len,
            teacher_prompt_len=teacher_prompt_lengths_D[i],
            topk_all=topk_all,
            topk=topk,
            vocab_size=vocab_size,
            skip_first_n_tokens=skip_first_n_tokens,
        )
        total_unskipped += unskipped
        total_active += active_count
        total_teacher_entropy += entropy
        targets_list[i] = target_tokens_NK
        weights_list[i] = weights_NK

    if fast_items:
        for chunk_start in range(0, len(fast_items), _TOPK_BATCH_CHUNK):
            chunk = fast_items[chunk_start : chunk_start + _TOPK_BATCH_CHUNK]
            if len(chunk) == 1:
                lp_buf = chunk[0][3]
            else:
                lp_buf = np.concatenate([item[3] for item in chunk], axis=0)
            probs_buf = np.empty_like(lp_buf)

            # In-place log-softmax + probabilities to bound peak scratch memory.
            row_max = lp_buf.max(axis=1, keepdims=True)
            lp_buf -= row_max
            np.exp(lp_buf, out=probs_buf)
            sum_exp = probs_buf.sum(axis=1, keepdims=True)
            probs_buf /= sum_exp
            np.log(sum_exp, out=sum_exp)
            lp_buf -= sum_exp
            total_teacher_entropy += float(-(probs_buf * lp_buf).sum(dtype=np.float64))
            del lp_buf

            offset = 0
            for i, v_arr, tok_MK, _ in chunk:
                n_rows = v_arr.size
                N = data_D[i].model_input.length
                target_tokens_NK = np.zeros((N, topk), dtype=np.int64)
                weights_NK = np.zeros((N, topk), dtype=np.float32)
                target_tokens_NK[v_arr] = tok_MK
                weights_NK[v_arr] = probs_buf[offset : offset + n_rows]
                targets_list[i] = target_tokens_NK
                weights_list[i] = weights_NK
                offset += n_rows
            del probs_buf

    new_datums = [
        tinker.Datum(
            model_input=datum.model_input,
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_numpy(targets_list[i]),  # type: ignore[arg-type]
                "weights": tinker.TensorData.from_numpy(weights_list[i]),  # type: ignore[arg-type]
            },
        )
        for i, datum in enumerate(data_D)
    ]

    metric_count = total_unskipped if count_unskipped else total_active
    metrics: dict[str, float] = {
        "sdft/teacher_truncated_count": float(truncated_count),
        "sdft/num_datums": float(n_datums),
        "sdft/topk": float(topk),
    }
    if metric_count > 0:
        metrics[metric_count_key] = metric_count
        metrics["sdft/mean_teacher_entropy"] = total_teacher_entropy / metric_count

    return new_datums, metrics


@trace.scope
async def build_topk_distillation_datums(
    data_D: list[tinker.Datum],
    metadata_D: list[dict[str, int]],
    teacher_client: tinker.SamplingClient,
    teacher_prompts_P: list[tinker.ModelInput],
    topk: int = 20,
    max_context_length: int = 32768,
    vocab_size: int | None = None,
    skip_first_n_tokens: int = 3,
) -> tuple[list[tinker.Datum], dict[str, float]]:
    """Build cross_entropy datums with top-K teacher soft targets.

    Teacher-forces each student completion through the teacher model to recover
    the teacher's top-K token distribution at each position using Tinker's
    ``topk_prompt_logprobs`` sampling API. Returns new datums with
    ``(N, K)``-shaped ``target_tokens`` and ``weights`` for ``cross_entropy``
    loss.

    This implements forward KL distillation restricted to the top-K vocabulary.
    At each of the T completion token positions, the loss is the cross-entropy
    between the teacher's renormalized top-K distribution and the student::

        L = (1/T) * sum_{t=1}^{T} [ -sum_{k=1}^{K} P_teacher(x_k|t) * log P_student(x_k|t) ]

    This is equivalent to forward KL (up to constant teacher entropy) over the
    top-K tokens that carry most of the probability mass. Validated to match
    full-vocabulary KL on the
    `reference implementation <https://github.com/idanshen/Self-Distillation>`_
    (68.04% vs 68.04% on tooluse with Qwen2.5-7B).

    Args:
        data_D: Datums from rollout (used for model_input and mask alignment).
        metadata_D: Per-datum metadata with ``group_idx`` mapping.
        teacher_client: SamplingClient for the teacher model.
        teacher_prompts_P: Per-problem teacher prompts (built by
            :func:`build_sdft_teacher_prompt`).
        topk: Number of top tokens to distill (K). K=20 is recommended.
        max_context_length: Maximum teacher context length.
        vocab_size: If set, filter out token IDs >= vocab_size (handles
            special tokens from vLLM that exceed the tokenizer's vocabulary).
        skip_first_n_tokens: Skip the first N completion tokens from the
            loss (default 3, matching the reference implementation).

    Returns:
        (new_datums, metrics) where new_datums have ``cross_entropy``
        loss_fn_inputs with ``target_tokens`` shape ``(N, K)`` and
        ``weights`` shape ``(N, K)``.
    """
    (
        topk_responses_D,
        teacher_prompt_lengths_D,
        completion_lengths_D,
        masks_D,
        truncated_count,
    ) = await _fetch_teacher_topk_responses(
        data_D, metadata_D, teacher_client, teacher_prompts_P, topk, max_context_length
    )

    return _build_topk_datums_from_responses(
        data_D=data_D,
        topk_responses_D=topk_responses_D,
        teacher_prompt_lengths_D=teacher_prompt_lengths_D,
        completion_lengths_D=completion_lengths_D,
        masks_D=masks_D,
        truncated_count=truncated_count,
        topk=topk,
        vocab_size=vocab_size,
        skip_first_n_tokens=skip_first_n_tokens,
        metric_count_key="sdft/total_completion_tokens",
        count_unskipped=True,
    )


@trace.scope
async def build_reverse_kl_datums(
    data_D: list[tinker.Datum],
    metadata_D: list[dict[str, int]],
    teacher_client: tinker.SamplingClient,
    teacher_prompts_P: list[tinker.ModelInput],
    topk: int = 20,
    max_context_length: int = 32768,
    vocab_size: int | None = None,
    skip_first_n_tokens: int = 3,
) -> tuple[list[tinker.Datum], dict[str, float]]:
    """Build datums for reverse-KL custom-loss training over the teacher's top-K.

    Teacher-forces each student completion through the teacher, extracts the
    teacher's top-K token distribution at every completion position, and
    renormalizes it.

    Tinker's ``forward_backward_custom`` only accepts ``loss_fn_inputs`` keys in
    ``{"target_tokens", "weights"}`` (and only JSON-serializable floats), so we
    pack the renormalized teacher probability into ``weights`` with ``0`` as
    the sentinel for both (a) invalid top-K slots (after vocab filtering) and
    (b) masked positions (prompt, trailing, or skipped). This matches the
    forward-KL CE encoding. :func:`reverse_kl_custom_loss` recovers the mask
    via ``weights > 0`` and reconstructs ``log q_renorm = log(weights)``.

    The loss (REINFORCE form, stop-grad on the advantage):

        L = sum_t sum_{k in S_t} p_renorm(x_k|t) * sg[log p_renorm - log q_renorm]
    """
    (
        topk_responses_D,
        teacher_prompt_lengths_D,
        completion_lengths_D,
        masks_D,
        truncated_count,
    ) = await _fetch_teacher_topk_responses(
        data_D, metadata_D, teacher_client, teacher_prompts_P, topk, max_context_length
    )

    return _build_topk_datums_from_responses(
        data_D=data_D,
        topk_responses_D=topk_responses_D,
        teacher_prompt_lengths_D=teacher_prompt_lengths_D,
        completion_lengths_D=completion_lengths_D,
        masks_D=masks_D,
        truncated_count=truncated_count,
        topk=topk,
        vocab_size=vocab_size,
        skip_first_n_tokens=skip_first_n_tokens,
        metric_count_key="sdft/total_completion_positions",
        count_unskipped=False,
    )


def reverse_kl_custom_loss(
    data: list[tinker.Datum],
    logprobs_list: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Analytical reverse-KL loss over the teacher's top-K (REINFORCE form).

    Consumes datums built by :func:`build_reverse_kl_datums`. The server
    returns student logprobs at the teacher-top-K ``target_tokens`` (shape
    ``(N, K)``); we renormalize student over those K slots, stop-grad the
    ``[log p_renorm - log q_renorm]`` bracket, and take the mass-weighted
    sum. Gradient flows only through the outer ``p_renorm`` weight, matching
    Tinker's ``importance_sampling`` convention.

    The per-slot ``weights`` carry renormalized teacher probability (``q_renorm``)
    at valid slots and ``0`` at padding slots or masked positions. We recover
    the per-slot validity mask via ``weights > 0`` and reconstruct
    ``log q_renorm = log(weights)`` for the KL computation.
    """
    device = logprobs_list[0].device if logprobs_list else torch.device("cpu")
    total_loss = torch.zeros((), device=device)
    sum_kl = 0.0
    sum_student_entropy = 0.0
    sum_positions = 0.0

    for i, datum in enumerate(data):
        student_logp_NK = logprobs_list[i]
        weights_NK = datum.loss_fn_inputs["weights"].to_torch()  # q_renorm or 0

        slot_mask_NK = weights_NK > 0  # (N, K)
        pos_count = float(slot_mask_NK.any(dim=-1).sum().item())
        if pos_count == 0.0:
            if student_logp_NK.requires_grad:
                total_loss = total_loss + student_logp_NK.sum() * 0.0
            continue

        slot_mask_f = slot_mask_NK.to(dtype=student_logp_NK.dtype)
        masked_logp = student_logp_NK.masked_fill(~slot_mask_NK, float("-inf"))
        log_p_renorm = torch.log_softmax(masked_logp, dim=-1)
        log_p_renorm = torch.nan_to_num(log_p_renorm, nan=0.0, neginf=0.0)
        p_renorm = log_p_renorm.exp() * slot_mask_f

        with torch.no_grad():
            teacher_log_renorm_NK = weights_NK.clamp(min=1e-30).log_().mul_(slot_mask_f)

        diff_NK = log_p_renorm - teacher_log_renorm_NK
        loss_d = (p_renorm * diff_NK.detach()).sum()
        total_loss = total_loss + loss_d

        with torch.no_grad():
            sum_kl += (p_renorm * diff_NK).sum().item()
            sum_student_entropy += -(p_renorm * log_p_renorm).sum().item()
            sum_positions += pos_count

    metrics: dict[str, float] = {"sdft/reverse_kl_loss": total_loss.item()}
    if sum_positions > 0:
        metrics["sdft/reverse_kl_mean"] = sum_kl / sum_positions
        metrics["sdft/student_entropy_mean"] = sum_student_entropy / sum_positions
    metrics["sdft/reverse_kl_positions"] = sum_positions

    return total_loss, metrics


@trace.scope
async def _train_step_reverse_kl(
    data_D: list[tinker.Datum],
    training_client: tinker.TrainingClient,
    learning_rate: float,
    num_substeps: int,
    metrics: dict[str, Any] | None = None,
) -> None:
    """Substep-pipelined custom forward/backward for the reverse-KL loss.

    Mirrors :func:`tinker_cookbook.rl.train.train_step` but uses
    ``forward_backward_custom`` with :func:`reverse_kl_custom_loss`.
    The datums produced by :func:`build_reverse_kl_datums` carry only
    ``target_tokens`` and ``weights`` (with ``0`` in ``weights`` acting as
    the mask sentinel), so no ``mask`` stripping is needed.
    """
    batches = split_list(data_D, min(num_substeps, len(data_D)))
    if not batches:
        return

    adam_params = tinker.AdamParams(learning_rate=learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    fwd_bwd_future = training_client.forward_backward_custom(batches[0], reverse_kl_custom_loss)
    optim_future = training_client.optim_step(adam_params)
    loss_metrics: dict[str, float] = {}
    optim_result: tinker.OptimStepResponse | None = None

    for i in range(len(batches)):
        if i + 1 < len(batches):
            next_fwd_bwd_future = training_client.forward_backward_custom(
                batches[i + 1], reverse_kl_custom_loss
            )
            next_optim_future = training_client.optim_step(adam_params)
        else:
            next_fwd_bwd_future = None
            next_optim_future = None

        fwd_bwd_result = await fwd_bwd_future
        if fwd_bwd_result.metrics:
            loss_metrics.update(fwd_bwd_result.metrics)
        optim_result = await optim_future

        if next_fwd_bwd_future is not None and next_optim_future is not None:
            fwd_bwd_future = next_fwd_bwd_future
            optim_future = next_optim_future

    if metrics is not None:
        metrics.update(loss_metrics)
        if optim_result is not None and optim_result.metrics:
            metrics.update(optim_result.metrics)


@chz.chz
class Config:
    """Configuration for SDFT training.

    Key parameters:

    - ``topk``: Number of top tokens for distillation (default 20). Set to 0
      for the importance-sampling fallback. K=20 matches full-vocabulary KL
      in practice.
    - ``learning_rate``: For LoRA, use 5e-4 to 1e-3. The top-K CE loss
      produces larger gradients than SFT at the same LR due to more
      completion tokens per step (on-policy generation), so use the lower
      end of the range.
    - ``teacher_sync_every``: Optional periodic hard-sync of student weights
      into the teacher (approximating EMA). ``None`` = static frozen teacher,
      which works comparably to EMA in our experiments.

    See :func:`main` for the training loop.
    """

    # Model
    model_name: str
    recipe_name: str
    renderer: Renderer
    lora_rank: int = 128
    base_url: str | None = None

    # Training
    learning_rate: float = 2e-5
    max_tokens: int = 2048
    temperature: float = 1.0
    loss_fn: LossFnType = "cross_entropy"

    # SDFT-specific
    topk: int = 20
    reverse: bool = False
    demo_template: str = DEFAULT_DEMO_TEMPLATE
    system_prompt: str | None = None
    teacher_sync_every: int | None = None
    max_context_length: int = 32768

    # Evaluation
    evaluator_builders: list[SamplingClientEvaluatorBuilder] = chz.field(default_factory=list)
    eval_every: int = 20
    save_every: int = 20

    # Standard infra
    num_substeps: int = 1
    log_path: str = chz.field(munger=lambda _, s: str(Path(s).expanduser()))
    wandb_project: str | None = None
    wandb_name: str | None = None
    # Display name for the Tinker session; defaults to wandb_name when set.
    session_name: str | None = None
    load_checkpoint_path: str | None = None
    max_steps: int | None = None

    enable_trace: bool = False
    span_chart_every: int = 0


@trace.scope
async def main(
    cfg: Config,
    sdft_dataset: SDFTBatchProvider,
    test_dataset: RLDataset | None = None,
) -> None:
    """Main training loop for SDFT.

    Runs on-policy self-distillation: at each step, the student generates
    completions, the teacher scores them (conditioned on the golden answer
    demonstration), and the student is trained to match the teacher's
    distribution.

    When ``cfg.topk > 0``, uses top-K distillation via Tinker's
    ``cross_entropy`` loss with ``(N, K)``-shaped soft targets. When
    ``cfg.topk == 0``, falls back to importance sampling with per-token
    advantages.

    Args:
        cfg: Training configuration. See :class:`Config`.
        sdft_dataset: Dataset providing (builders, questions, golden_answers)
            batches. Use :class:`~tinker_cookbook.recipes.sdft.datasets.SDFTDataset`.
        test_dataset: Optional test dataset for periodic evaluation.
    """
    if cfg.reverse and cfg.topk == 0:
        raise ValueError(
            "reverse=True requires topk>0: the analytical reverse KL runs over "
            "the teacher's top-K set, which doesn't exist when topk=0."
        )

    ml_logger = ml_log.setup_logging(
        log_dir=cfg.log_path,
        wandb_project=cfg.wandb_project,
        config=cfg,
        wandb_name=cfg.wandb_name,
    )
    store = ml_logger.store
    if cfg.enable_trace:
        current_task = asyncio.current_task()
        if current_task is not None:
            current_task.set_name("main")
        trace_events_path = str(Path(cfg.log_path) / "trace_events.jsonl")
        logger.info(f"Tracing enabled. Events saved to {trace_events_path}")
        trace.trace_init(output_file=trace_events_path)

    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("pylatexenc").setLevel(logging.WARNING)

    # Resume handling
    resume_info = checkpoint_utils.get_last_checkpoint(cfg.log_path)
    start_batch = resume_info.batch if resume_info else 0

    # Service and training client setup
    session_display_name = resolve_session_display_name(
        session_name=cfg.session_name,
        wandb_name=cfg.wandb_name,
    )
    if session_display_name is not None:
        logger.info(f"Tinker session display name: {session_display_name}")
    service_client = tinker.ServiceClient(
        base_url=cfg.base_url,
        user_metadata=recipe_user_metadata(cfg.recipe_name),
        display_name=session_display_name,
    )
    user_metadata: dict[str, str] = {}
    if wandb_link := ml_logger.get_logger_url():
        user_metadata["wandb_link"] = wandb_link
    checkpoint_utils.add_renderer_to_user_metadata(user_metadata, cfg.renderer)

    if resume_info:
        await checkpoint_utils.check_renderer_for_checkpoint_async(
            service_client, resume_info.state_path, cfg.renderer
        )
        training_client = await service_client.create_training_client_from_state_with_optimizer(
            resume_info.state_path, user_metadata=user_metadata
        )
        logger.info(f"Resumed training from {resume_info.state_path}")
    elif cfg.load_checkpoint_path:
        await checkpoint_utils.check_renderer_for_checkpoint_async(
            service_client, cfg.load_checkpoint_path, cfg.renderer
        )
        training_client = await service_client.create_training_client_from_state(
            cfg.load_checkpoint_path, user_metadata=user_metadata
        )
        logger.info(f"Loaded weights from {cfg.load_checkpoint_path}")
    else:
        training_client = await service_client.create_lora_training_client(
            cfg.model_name, rank=cfg.lora_rank, user_metadata=user_metadata
        )

    tokenizer = get_tokenizer(cfg.model_name)
    renderer = cfg.renderer

    num_batches = len(sdft_dataset)
    if cfg.max_steps is not None:
        num_batches = min(cfg.max_steps, num_batches)
    logger.info(f"Will train on {num_batches} batches")

    # Evaluators
    evaluators: list[SamplingClientEvaluator] = [e() for e in cfg.evaluator_builders]
    if test_dataset is not None:
        evaluators.append(RLTestSetEvaluator(test_dataset, max_tokens=cfg.max_tokens))

    # Teacher sampling client (same base model, static weights by default)
    teacher_client = service_client.create_sampling_client(base_model=cfg.model_name).result()
    logger.info(f"Created static teacher sampling client for {cfg.model_name}")

    checkpoint_mgr = checkpoint_utils.CheckpointManager(
        training_client=training_client,
        service_client=service_client,
        log_path=cfg.log_path,
        save_every=cfg.save_every,
        store=store,
    )

    # Initial sampling client for student
    sampling_client, _ = await save_checkpoint_and_get_sampling_client(
        training_client, checkpoint_mgr, start_batch, start_batch
    )

    log_path = Path(cfg.log_path)

    for i_batch in range(start_batch, num_batches):
        metrics: dict[str, Any] = {
            "progress/batch": i_batch,
            "optim/lr": cfg.learning_rate,
            "progress/done_frac": (i_batch + 1) / num_batches,
        }

        with trace.trace_iteration(step=i_batch) as window:
            # Evaluation
            if cfg.eval_every > 0 and i_batch % cfg.eval_every == 0:
                async with trace.scope_span("run_evals"):
                    for evaluator in evaluators:
                        eval_metrics = await evaluator(sampling_client)
                        metrics.update({f"test/{k}": v for k, v in eval_metrics.items()})

            # Get batch: builders + questions + golden answers
            builders_P, questions_P, golden_answers_P = sdft_dataset.get_batch(i_batch)

            # Rollout: student generates completions on-policy.
            # Uses the RL rollout infrastructure (do_group_rollout) rather than
            # raw sampling so that group_size > 1 and multi-turn environments
            # work out of the box. With the default group_size=1, this is
            # equivalent to a single sample call per problem.
            async with trace.scope_span("sample"):
                trajectory_groups_raw = await asyncio.gather(
                    *[
                        asyncio.create_task(
                            do_group_rollout_and_filter_constant_reward(
                                sampling_client,
                                builder,
                                temperature=cfg.temperature,
                                max_tokens=cfg.max_tokens,
                                do_remove_constant_reward_groups=False,
                            ),
                            name=f"sample_task_{i}",
                        )
                        for i, builder in enumerate(builders_P)
                    ],
                )
            trajectory_groups_P: list[TrajectoryGroup] = [
                tg for tg in trajectory_groups_raw if tg is not None
            ]

            # Compute trajectory metrics
            taglist_P = [b.logging_tags() for b in builders_P]
            metrics.update(compute_trajectory_metrics(trajectory_groups_P, taglist_P))

            # Assemble training data (advantages start as 0 since rewards are all 0)
            async with trace.scope_span("assemble_training_data"):
                advantages_P = compute_advantages(trajectory_groups_P)
                data_D, metadata_D = assemble_training_data(trajectory_groups_P, advantages_P)

            # Log one example
            if data_D:
                logger.info(colorize_example(data_D[0], tokenizer, key="mask"))

            # Build teacher prompts (one per problem)
            teacher_prompts_P = [
                build_sdft_teacher_prompt(
                    question=question,
                    golden_answer=golden_answer,
                    renderer=renderer,
                    system_prompt=cfg.system_prompt,
                    demo_template=cfg.demo_template,
                )
                for question, golden_answer in zip(questions_P, golden_answers_P)
            ]

            if cfg.topk > 0 and cfg.reverse:
                # Analytical reverse KL over teacher top-K via custom loss
                async with trace.scope_span("build_reverse_kl_datums"):
                    rev_datums, rev_metrics = await build_reverse_kl_datums(
                        data_D,
                        metadata_D,
                        teacher_client,
                        teacher_prompts_P,
                        topk=cfg.topk,
                        max_context_length=cfg.max_context_length,
                        vocab_size=len(tokenizer),
                    )
                metrics.update(rev_metrics)

                async with trace.scope_span("train"):
                    await _train_step_reverse_kl(
                        data_D=rev_datums,
                        training_client=training_client,
                        learning_rate=cfg.learning_rate,
                        num_substeps=cfg.num_substeps,
                        metrics=metrics,
                    )
            elif cfg.topk > 0:
                # Top-K CE distillation (forward KL)
                async with trace.scope_span("build_topk_distillation_datums"):
                    topk_datums, topk_metrics = await build_topk_distillation_datums(
                        data_D,
                        metadata_D,
                        teacher_client,
                        teacher_prompts_P,
                        topk=cfg.topk,
                        max_context_length=cfg.max_context_length,
                        vocab_size=len(tokenizer),
                    )
                metrics.update(topk_metrics)

                async with trace.scope_span("train"):
                    # Top-K CE only (no IS, no student renormalization)
                    await train_step(
                        data_D=topk_datums,
                        training_client=training_client,
                        learning_rate=cfg.learning_rate,
                        num_substeps=cfg.num_substeps,
                        loss_fn="cross_entropy",
                        metrics=metrics,
                    )
            else:
                # DEPRECATED: single-sample importance-sampling approximation of
                # reverse KL. Superseded by `reverse=True` (analytical top-K
                # reverse KL over the teacher distribution). Kept only so that
                # historical configs with `topk=0` continue to run; new work
                # should set `topk>0` and toggle `reverse` for the forward/reverse
                # choice.
                async with trace.scope_span("compute_sdft_advantages"):
                    is_metrics = await compute_sdft_advantages(
                        data_D,
                        metadata_D,
                        teacher_client,
                        teacher_prompts_P,
                        max_context_length=cfg.max_context_length,
                    )
                metrics.update(is_metrics)

                async with trace.scope_span("train"):
                    await train_step(
                        data_D=data_D,
                        training_client=training_client,
                        learning_rate=cfg.learning_rate,
                        num_substeps=cfg.num_substeps,
                        loss_fn=cfg.loss_fn,
                        metrics=metrics,
                    )

            # Refresh sampling client
            sampling_client, _ = await save_checkpoint_and_get_sampling_client(
                training_client, checkpoint_mgr, i_batch + 1
            )

            # Optional teacher hard-sync
            if cfg.teacher_sync_every and (i_batch + 1) % cfg.teacher_sync_every == 0:
                sync_name = f"teacher_sync_{i_batch + 1}"
                sync_future = training_client.save_weights_for_sampler(sync_name)
                sync_result = await sync_future
                teacher_client = service_client.create_sampling_client(
                    base_model=cfg.model_name, model_path=sync_result.path
                ).result()
                logger.info(f"Synced teacher weights at step {i_batch + 1}")

        # Log timing
        metrics.update(window.get_timing_metrics())
        window.save_timing(i_batch, store=store)
        if cfg.span_chart_every > 0 and i_batch % cfg.span_chart_every == 0:
            trace.save_gantt_chart_html(
                window, i_batch, log_path / f"timing_gantt_{i_batch:06d}.html"
            )
        ml_logger.log_metrics(metrics, step=i_batch)

    # Final checkpoint
    if start_batch < num_batches:
        await checkpoint_mgr.save_final_async(loop_state={"batch": num_batches})

    ml_logger.close()
    logger.info("SDFT training completed successfully")
