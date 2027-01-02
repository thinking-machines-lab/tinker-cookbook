"""
Data processing functions for RL training.

Contains functions for computing advantages, converting trajectories to training data,
and assembling training batches.
"""

import dataclasses
import logging
from collections.abc import Sequence
from typing import cast

import numpy as np
import tinker
import torch
from tinker import TensorData

from tinker_cookbook.exceptions import DataValidationError
from tinker_cookbook.rl.types import PARSE_ERROR_MASKED_METRIC_KEY, Trajectory, TrajectoryGroup
from tinker_cookbook.utils.misc_utils import all_same, safezip

logger = logging.getLogger(__name__)


def compute_advantages(trajectory_groups_P: list[TrajectoryGroup]) -> list[torch.Tensor]:
    """Compute advantages for each trajectory, centered within groups.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories,
            where each group's rewards are centered independently.

    Returns:
        list[torch.Tensor]: Per-group advantage tensors of shape ``(G,)``,
            where ``G`` is the number of trajectories in each group.
    """
    advantages_P: list[torch.Tensor] = []

    for traj_group in trajectory_groups_P:
        rewards_G = torch.tensor(traj_group.get_total_rewards())
        # Center advantages within the group
        advantages_G = rewards_G - rewards_G.mean()
        advantages_P.append(advantages_G)

    return advantages_P


FlatObElem = int | tinker.ModelInputChunk
FlatOb = list[FlatObElem]


def _is_prefix(seq1: FlatOb, seq2: FlatOb) -> bool:
    """
    Check if seq1 is a prefix of seq2.
    """
    return len(seq1) <= len(seq2) and seq2[: len(seq1)] == seq1


def _flat_ob_token_len(flat_ob: FlatOb) -> int:
    out = 0
    for elem in flat_ob:
        if isinstance(elem, int):
            out += 1
        else:
            out += elem.length
    return out


def _flat_ob_to_model_input(flat_ob: FlatOb) -> tinker.ModelInput:
    out: list[tinker.ModelInputChunk] = []
    current_text_chunk: list[int] = []

    def flush_text_chunk():
        if current_text_chunk:
            out.append(tinker.EncodedTextChunk(tokens=current_text_chunk))
            current_text_chunk.clear()

    for elem in flat_ob:
        if isinstance(elem, int):
            current_text_chunk.append(elem)
        else:
            flush_text_chunk()
            out.append(elem)
    flush_text_chunk()
    return tinker.ModelInput(chunks=out)


def _flatten_chunks(chunks: list[tinker.ModelInputChunk]) -> FlatOb:
    out: FlatOb = []
    for chunk in chunks:
        if isinstance(chunk, tinker.EncodedTextChunk):
            out.extend(chunk.tokens)
        else:
            out.append(chunk)
    return out


ProvenanceSpan = tinker.PromptProvenanceSpan | tinker.SampledProvenanceSpan


def _drop_first_position(spans: list[ProvenanceSpan]) -> list[ProvenanceSpan]:
    """The spans for the same tokens with the first position removed."""
    first = spans[0]
    rest = spans[1:]
    if first.length == 1:
        return rest
    return [dataclasses.replace(first, offset=first.offset + 1, length=first.length - 1), *rest]


def _drop_last_position(spans: list[ProvenanceSpan]) -> list[ProvenanceSpan]:
    """The spans for the same tokens with the last position removed."""
    last = spans[-1]
    rest = spans[:-1]
    if last.length == 1:
        return rest
    return [*rest, dataclasses.replace(last, length=last.length - 1)]


_SequencePart = Sequence[int] | tinker.ModelInputChunk
_ENCODED_TEXT_CHUNK_CLS = tinker.EncodedTextChunk
_PROMPT_SPAN_CLS = tinker.PromptProvenanceSpan
_SAMPLED_SPAN_CLS = tinker.SampledProvenanceSpan


def _empty_chunk_refs(n: int) -> list[tinker.ModelInputChunk | None]:
    return [None] * n


def _extract_tail_parts(
    ob_chunks: list[tinker.ModelInputChunk], start: int
) -> tuple[list[_SequencePart], int]:
    """Extract non-empty text token sequences and non-text chunks from ``ob_chunks[start:]``."""
    delta_parts: list[_SequencePart] = []
    delta_len = 0
    for chunk in ob_chunks[start:]:
        if type(chunk) is _ENCODED_TEXT_CHUNK_CLS or isinstance(chunk, _ENCODED_TEXT_CHUNK_CLS):
            toks = chunk.tokens
            if toks:
                delta_parts.append(toks)
                delta_len += len(toks)
        else:
            delta_parts.append(chunk)
            delta_len += chunk.length
    return delta_parts, delta_len


def _match_prefix_parts(
    acc_parts: list[_SequencePart],
    acc_refs: list[tinker.ModelInputChunk | None] | None,
    ob_chunks: list[tinker.ModelInputChunk],
) -> tuple[bool, list[_SequencePart], int]:
    """Verify that ``acc_parts`` is a prefix of flattened ``ob_chunks`` without flattening.

    Returns ``(is_prefix, delta_parts, delta_token_len)``. When ``acc_refs`` is
    populated (multi-chunk trajectories), fully matched entries are promoted to
    the chunk objects from ``ob_chunks`` so subsequent turns verify shared
    prefix chunks in O(1) by object identity.
    """
    n_acc = len(acc_parts)
    n_ob = len(ob_chunks)

    # Fast path: single accumulated text run vs single observation EncodedTextChunk.
    if n_acc == 1 and n_ob == 1:
        a0 = acc_parts[0]
        o0 = ob_chunks[0]
        if type(a0) is list and (
            type(o0) is _ENCODED_TEXT_CHUNK_CLS or isinstance(o0, _ENCODED_TEXT_CHUNK_CLS)
        ):
            o_toks = o0.tokens
            n = len(a0)
            o_len = len(o_toks)
            if o_len >= n and (
                a0 is o_toks or (o_len == n and a0 == o_toks) or (o_len > n and o_toks[:n] == a0)
            ):
                if o_len > n:
                    return True, [o_toks[n:]], o_len - n
                return True, [], 0
            return False, [], 0

    i_acc = 0
    acc_off = 0
    j_ob = 0

    # Fast path: skip previously verified prefix chunks by object identity.
    if acc_refs is not None and acc_off == 0:
        while i_acc < n_acc and j_ob < n_ob and ob_chunks[j_ob] is acc_refs[i_acc]:
            i_acc += 1
            j_ob += 1
        if i_acc == n_acc:
            delta_parts, delta_len = _extract_tail_parts(ob_chunks, j_ob)
            return True, delta_parts, delta_len

    while j_ob < n_ob:
        ob_chunk = ob_chunks[j_ob]
        if type(ob_chunk) is _ENCODED_TEXT_CHUNK_CLS or isinstance(
            ob_chunk, _ENCODED_TEXT_CHUNK_CLS
        ):
            ob_toks = ob_chunk.tokens
            ob_len = len(ob_toks)
            if ob_len == 0:
                j_ob += 1
                continue
            ob_pos = 0

            # Tight identity / full-match loop when aligned on chunk boundaries.
            if acc_off == 0:
                while i_acc < n_acc:
                    a = acc_parts[i_acc]
                    if type(a) is not list:
                        break
                    if a is ob_toks:
                        if acc_refs is not None:
                            acc_refs[i_acc] = ob_chunk
                        i_acc += 1
                        ob_pos = ob_len
                        break
                    if len(a) == ob_len:
                        if a != ob_toks:
                            return False, [], 0
                        if acc_refs is not None:
                            acc_refs[i_acc] = ob_chunk
                        i_acc += 1
                        ob_pos = ob_len
                        break
                    break

            while ob_pos < ob_len and i_acc < n_acc:
                a = acc_parts[i_acc]
                if type(a) is not list:
                    return False, [], 0
                a_rem = len(a) - acc_off
                ob_rem = ob_len - ob_pos
                cmp_len = a_rem if a_rem < ob_rem else ob_rem
                if acc_off == 0 and ob_pos == 0:
                    if a_rem == ob_len:
                        if a != ob_toks:
                            return False, [], 0
                        if acc_refs is not None:
                            acc_refs[i_acc] = ob_chunk
                    elif a_rem == cmp_len:
                        if a != ob_toks[:cmp_len]:
                            return False, [], 0
                    else:
                        if a[:cmp_len] != ob_toks:
                            return False, [], 0
                elif a[acc_off : acc_off + cmp_len] != ob_toks[ob_pos : ob_pos + cmp_len]:
                    return False, [], 0
                if a_rem == cmp_len:
                    i_acc += 1
                    acc_off = 0
                else:
                    acc_off += cmp_len
                ob_pos += cmp_len

            if i_acc == n_acc and ob_pos < ob_len:
                delta_parts: list[_SequencePart] = [ob_toks[ob_pos:]]
                delta_len = ob_len - ob_pos
                if j_ob + 1 < n_ob:
                    tail_parts, tail_len = _extract_tail_parts(ob_chunks, j_ob + 1)
                    delta_parts.extend(tail_parts)
                    delta_len += tail_len
                return True, delta_parts, delta_len
        else:
            if acc_off != 0:
                return False, [], 0
            if i_acc >= n_acc:
                delta_parts, delta_len = _extract_tail_parts(ob_chunks, j_ob)
                return True, delta_parts, delta_len
            a = acc_parts[i_acc]
            if type(a) is list or (a is not ob_chunk and a != ob_chunk):
                return False, [], 0
            if acc_refs is not None:
                acc_refs[i_acc] = ob_chunk
            i_acc += 1
            if i_acc == n_acc:
                delta_parts, delta_len = _extract_tail_parts(ob_chunks, j_ob + 1)
                return True, delta_parts, delta_len
        j_ob += 1

    return (i_acc == n_acc), [], 0


def _build_datum_from_parts(
    parts: list[_SequencePart],
    total_len: int,
    sampled_logprobs: list[float],
    advantages: list[int | float],
    mask: list[float],
    spans: list[ProvenanceSpan] | None,
) -> tinker.Datum:
    """Coalesce adjacent text parts and emit a right-shifted/left-shifted Datum."""
    n = len(parts)
    if n == 0:
        raise DataValidationError(
            "The last chunk must be a text chunk. This is because images are 0-loss anyways, so we should remove them beforehand."
        )
    last_part = parts[-1]
    if type(last_part) is not list and not isinstance(last_part, _ENCODED_TEXT_CHUNK_CLS):
        raise DataValidationError(
            "The last chunk must be a text chunk. This is because images are 0-loss anyways, so we should remove them beforehand."
        )
    if total_len < 2:
        raise DataValidationError("need at least 2 tokens for input/target split")

    if n == 1 and type(last_part) is list:
        input_tokens_T = tinker.ModelInput(
            chunks=[_ENCODED_TEXT_CHUNK_CLS(tokens=list(last_part[:-1]))]
        )
        target_tokens_T = last_part[1:]
    else:
        input_chunks: list[tinker.ModelInputChunk] = []
        target_tokens_T = []
        cur_run: list[int] = []
        first = True

        for part in parts:
            if type(part) is list:
                if first:
                    first = False
                    if len(part) > 1:
                        target_tokens_T.extend(part[1:])
                else:
                    target_tokens_T.extend(part)
                cur_run.extend(part)
            else:
                non_text_chunk = cast(tinker.ModelInputChunk, part)
                clen = non_text_chunk.length
                if first:
                    first = False
                    if clen > 1:
                        target_tokens_T.extend([0] * (clen - 1))
                else:
                    target_tokens_T.extend([0] * clen)
                if cur_run:
                    input_chunks.append(_ENCODED_TEXT_CHUNK_CLS(tokens=cur_run))
                    cur_run = []
                input_chunks.append(non_text_chunk)

        if cur_run:
            cur_run.pop()
            if cur_run:
                input_chunks.append(_ENCODED_TEXT_CHUNK_CLS(tokens=cur_run))
        input_tokens_T = tinker.ModelInput(chunks=input_chunks)

    # Preserve exact dtype semantics of torch.tensor(advantages) (float32 if any float
    # entry survives the [1:] shift, otherwise int64 for observation-only datums).
    adv_dtype = (
        np.float32
        if (type(advantages[-1]) is float or any(type(x) is float for x in advantages))
        else np.int64
    )
    target_td = TensorData.from_numpy(np.array(target_tokens_T, dtype=np.int64))
    del target_tokens_T
    logprobs_td = TensorData.from_numpy(np.array(sampled_logprobs, dtype=np.float32))
    sampled_logprobs.clear()
    advantages_td = TensorData.from_numpy(np.array(advantages, dtype=adv_dtype))
    advantages.clear()
    mask_td = TensorData.from_numpy(np.array(mask, dtype=np.float32))
    mask.clear()

    datum = tinker.Datum(
        model_input=input_tokens_T,
        loss_fn_inputs={
            "target_tokens": target_td,
            "logprobs": logprobs_td,
            "advantages": advantages_td,
            "mask": mask_td,
        },
    )
    if not spans:
        return datum
    # The input drops the last token of the sequence and the targets drop the first.
    target_spans = _drop_first_position(spans)
    if not any(isinstance(span, _SAMPLED_SPAN_CLS) for span in target_spans):
        return datum
    return datum.with_provenance(
        model_input=_drop_last_position(spans), loss_fn_inputs=target_spans
    )


def trajectory_to_data(
    traj: Trajectory, traj_advantage: float, include_provenance: bool = True
) -> list[tinker.Datum]:
    """Return one or more Datum objects corresponding to the trajectory.

    If the sequence grows by appending, i.e., each successive observation contains
    the previous observation+action as a prefix, then we can return a single Datum.
    However, if we get a sequence that's not an extension of the previous sequence,
    then that results in a new Datum.

    For example, let O1 denote a chunk of observation tokens, and let A1 denote an action.

    Then let's say ob_ac_pairs is as follows.

    (O1, A1)
    (O1+A1+O2, A2)
    (O3, A3)

    Then we will merge the first two observation-action pairs into a single Datum,
    and the last observation-action pair into a separate Datum.

    Args:
        traj (Trajectory): A single trajectory containing transitions
            (observation-action pairs).
        traj_advantage (float): The scalar advantage to assign to all action
            tokens in this trajectory.
        include_provenance (bool): Whether to record where each token came from
            (``Datum.with_provenance``): observation tokens are positions in
            the prompt of the sampling request that saw them, and action
            tokens are the sampled tokens of their sequence. A datum gets
            provenance only if every action in it has a ``sequence_id`` and
            at least one action token is a target. Defaults to True.

    Returns:
        list[tinker.Datum]: One or more training datums, each containing
            model input, targets, sampled log-probs, advantages, and masks.
    """
    acc_parts: list[_SequencePart] = []
    acc_refs: list[tinker.ModelInputChunk | None] | None = None
    acc_token_len = 0
    acc_is_single_text = False
    sampled_logprobs: list[float] = []
    advantages: list[int | float] = []
    mask: list[float] = []
    # Where each token of the current datum came from, while every action so far
    # has a sequence_id; None once one doesn't (or if not include_provenance).
    spans: list[ProvenanceSpan] | None = [] if include_provenance else None

    data: list[tinker.Datum] = []
    for transition in traj.transitions:
        ob_chunks = transition.ob.chunks
        ac_with_logprobs = transition.ac
        ac_tokens = ac_with_logprobs.tokens
        n_ac = len(ac_tokens)

        if acc_token_len == 0:
            delta_parts, delta_ob_len = _extract_tail_parts(ob_chunks, 0)
        else:
            is_prefix, delta_parts, delta_ob_len = _match_prefix_parts(
                acc_parts, acc_refs, ob_chunks
            )
            if not is_prefix:
                data.append(
                    _build_datum_from_parts(
                        acc_parts,
                        acc_token_len,
                        sampled_logprobs,
                        advantages,
                        mask,
                        spans,
                    )
                )
                acc_parts = []
                acc_refs = None
                acc_token_len = 0
                acc_is_single_text = False
                sampled_logprobs = []
                advantages = []
                mask = []
                spans = [] if include_provenance else None
                delta_parts, delta_ob_len = _extract_tail_parts(ob_chunks, 0)

        # A transition with no tokens (e.g. a rollout that ended before its first
        # turn) contributes nothing to the datum, so it needs no provenance.
        sequence_id = ac_with_logprobs.sequence_id
        if sequence_id is None and (delta_ob_len > 0 or n_ac):
            spans = None
        if spans is not None and sequence_id is not None:
            # The new observation tokens are the end of this request's prompt.
            if delta_ob_len > 0:
                spans.append(
                    _PROMPT_SPAN_CLS(
                        sequence_id=sequence_id, offset=acc_token_len, length=delta_ob_len
                    )
                )
            if n_ac:
                spans.append(_SAMPLED_SPAN_CLS(sequence_id=sequence_id, length=n_ac))

        # Parse-error turns flagged for masking (ParseErrorPolicy.mask_error_turns)
        # contribute no training signal: their action tokens get mask=0 and
        # advantage=0, while surrounding turns train normally.
        masked = float(transition.metrics.get(PARSE_ERROR_MASKED_METRIC_KEY, 0.0)) >= 1.0
        action_mask = 0.0 if masked else 1.0
        action_advantage = 0.0 if masked else traj_advantage

        # Update accumulated sequence parts. For pure-text single-chunk observations,
        # coalesce into one flat text list so subsequent single-chunk turns compare
        # with a single slice; for multi-chunk observations, keep chunk boundaries
        # intact so shared prefix chunks match in O(1) by object identity.
        if (
            (acc_parts or delta_parts or n_ac)
            and len(ob_chunks) == 1
            and (
                type(ob_chunks[0]) is _ENCODED_TEXT_CHUNK_CLS
                or isinstance(ob_chunks[0], _ENCODED_TEXT_CHUNK_CLS)
            )
            and (not delta_parts or (len(delta_parts) == 1 and type(delta_parts[0]) is list))
            and (acc_is_single_text or all(type(p) is list for p in acc_parts))
        ):
            if acc_is_single_text and not delta_parts:
                if n_ac:
                    cast(list[int], acc_parts[0]).extend(ac_tokens)
            elif acc_is_single_text and len(delta_parts) == 1:
                acc_flat = cast(list[int], acc_parts[0])
                acc_flat.extend(cast(list[int], delta_parts[0]))
                if n_ac:
                    acc_flat.extend(ac_tokens)
            else:
                flat: list[int] = []
                for p in acc_parts:
                    flat.extend(cast(list[int], p))
                for p in delta_parts:
                    flat.extend(cast(list[int], p))
                if n_ac:
                    flat.extend(ac_tokens)
                if flat:
                    acc_parts = [flat]
                    acc_refs = None
                    acc_is_single_text = True
        else:
            extra = len(delta_parts) + (1 if n_ac else 0)
            if acc_refs is None and len(acc_parts) + extra > 1:
                acc_refs = _empty_chunk_refs(len(acc_parts) + extra)
            elif acc_refs is not None and extra:
                acc_refs.extend(_empty_chunk_refs(extra))
            if delta_parts:
                acc_parts.extend(delta_parts)
            if n_ac:
                acc_parts.append(ac_tokens)
            acc_is_single_text = False

        prev_acc_len = acc_token_len
        acc_token_len += delta_ob_len + n_ac

        # Append shifted (drop position 0 of each datum directly to avoid [1:] list copies).
        skip = 1 if (prev_acc_len == 0 and (delta_ob_len > 0 or n_ac > 0)) else 0
        if delta_ob_len > skip:
            n_pad = delta_ob_len - skip
            skip = 0
            sampled_logprobs.extend([0.0] * n_pad)
            advantages.extend([0] * n_pad)
            mask.extend([0.0] * n_pad)
        else:
            skip -= delta_ob_len
        if n_ac > skip:
            sampled_logprobs.extend(
                ac_with_logprobs.logprobs[skip:] if skip else ac_with_logprobs.logprobs
            )
            n_keep = n_ac - skip
            advantages.extend([action_advantage] * n_keep)
            mask.extend([action_mask] * n_keep)

    if acc_token_len > 0:
        data.append(
            _build_datum_from_parts(
                acc_parts,
                acc_token_len,
                sampled_logprobs,
                advantages,
                mask,
                spans,
            )
        )

    return data


def assemble_training_data(
    trajectory_groups_P: list[TrajectoryGroup],
    advantages_P: list[torch.Tensor],
    include_provenance: bool = True,
) -> tuple[list[tinker.Datum], list[dict[str, int]]]:
    """Convert trajectories to training data format.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories
            to convert into training datums.
        advantages_P (list[torch.Tensor]): Per-group advantage tensors,
            one per trajectory group, as returned by :func:`compute_advantages`.
        include_provenance (bool): Passed to :func:`trajectory_to_data`.
            Defaults to True.

    Returns:
        tuple[list[tinker.Datum], list[dict[str, int]]]: A flat list of
            training datums and a parallel list of metadata dicts mapping
            each datum back to its ``group_idx`` and ``traj_idx``.
    """
    data_D: list[tinker.Datum] = []
    metadata_D: list[dict[str, int]] = []

    for i_group, (traj_group, advantages_G) in enumerate(
        safezip(trajectory_groups_P, advantages_P)
    ):
        for i_traj, (traj, traj_advantage) in enumerate(
            safezip(traj_group.trajectories_G, advantages_G)
        ):
            # Build the full sequence from the trajectory
            new_data = trajectory_to_data(
                traj, float(traj_advantage), include_provenance=include_provenance
            )
            data_D.extend(new_data)
            metadata_D.extend([{"group_idx": i_group, "traj_idx": i_traj} for _ in new_data])

    return data_D, metadata_D


def remove_constant_reward_groups(
    trajectory_groups_P: list[TrajectoryGroup],
) -> list[TrajectoryGroup]:
    """Filter out trajectory groups where all trajectories received the same reward.

    Groups with uniform rewards produce zero advantage for every trajectory,
    contributing no gradient signal.  Removing them avoids wasted compute.
    If *all* groups are uniform, a single group is returned so downstream code
    that expects a non-empty list does not break.

    Args:
        trajectory_groups_P (list[TrajectoryGroup]): Groups of trajectories
            to filter.

    Returns:
        list[TrajectoryGroup]: The subset of groups that contain at least two
            distinct reward values, or a singleton list if every group was
            uniform.
    """
    new_groups: list[TrajectoryGroup] = []
    for group in trajectory_groups_P:
        if not all_same(group.get_total_rewards()):
            new_groups.append(group)
    if not new_groups:
        logger.warning("All rewards are uniform. There will be no gradient")
        return trajectory_groups_P[0:1]  # return singleton list in case empty
        # list will cause problems
    return new_groups
