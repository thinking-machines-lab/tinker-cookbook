import logging
import math
from typing import Literal

import tinker
import torch

from tinker_cookbook.exceptions import DataValidationError
from tinker_cookbook.tokenizer_utils import Tokenizer

_logged_reduction_modes: set[str] = set()

logger = logging.getLogger(__name__)


def compute_mean_nll(
    logprobs_list: list[tinker.TensorData], weights_list: list[tinker.TensorData]
) -> float:
    """Compute weighted mean negative log-likelihood across a batch.

    For each (logprobs, weights) pair the dot product gives the weighted
    log-probability; the result is ``-sum(logprobs * weights) / sum(weights)``
    over the entire batch.

    Args:
        logprobs_list (list[tinker.TensorData]): Per-token log-probabilities
            returned by a forward pass, one entry per datum in the batch.
        weights_list (list[tinker.TensorData]): Per-token loss weights aligned
            with ``logprobs_list``.

    Returns:
        float: The mean NLL, or ``nan`` if total weight is zero.
    """
    total_weighted_logprobs = 0.0
    total_weights = 0.0

    for logprobs, weights in zip(logprobs_list, weights_list, strict=True):
        logprobs_torch = logprobs.to_torch()
        weights_torch = weights.to_torch()
        total_weighted_logprobs += logprobs_torch.dot(weights_torch)
        total_weights += weights_torch.sum()

    if total_weights == 0:
        logger.warning("No valid weights found for NLL computation")
        return float("nan")

    return float(-total_weighted_logprobs / total_weights)


def _counted_byte_count(token_ids: list[int], counted: list[bool], tokenizer: Tokenizer) -> int:
    """UTF-8 byte count of the ``counted`` tokens, decoded per contiguous run.

    ``counted[i]`` marks whether ``token_ids[i]`` contributes to BPB (i.e. it is
    trained and not a special token). Contiguous runs of counted tokens are
    decoded separately so that gaps (untrained or special tokens) don't merge
    unrelated spans across the hole.

    Args:
        token_ids (list[int]): Target token IDs.
        counted (list[bool]): Per-token inclusion mask, aligned with
            ``token_ids``.
        tokenizer (Tokenizer): Tokenizer used to decode tokens back to text.

    Returns:
        int: Total number of UTF-8 bytes across all counted spans.
    """
    total_bytes = 0
    run: list[int] = []
    for token_id, is_counted in zip(token_ids, counted, strict=True):
        if is_counted:
            run.append(token_id)
        elif run:
            total_bytes += _decoded_byte_length(run, tokenizer)
            run = []
    if run:
        total_bytes += _decoded_byte_length(run, tokenizer)
    return total_bytes


def _decoded_byte_length(token_ids: list[int], tokenizer: Tokenizer) -> int:
    """UTF-8 byte length of ``token_ids`` decoded to text.

    Decodes with ``skip_special_tokens=False``; the caller is responsible for
    excluding special tokens beforehand so the numerator and denominator cover
    the same span.
    """
    text = tokenizer.decode(token_ids, skip_special_tokens=False)
    if isinstance(text, list):
        # Some tokenizers can return a list of piece strings; join them.
        text = "".join(text)
    return len(text.encode("utf-8"))


def _special_token_ids(tokenizer: Tokenizer) -> frozenset[int]:
    special_ids = getattr(tokenizer, "all_special_ids", None) or []
    return frozenset(int(token_id) for token_id in special_ids if token_id is not None)


def _is_special_token(
    token_id: int,
    tokenizer: Tokenizer,
    special_ids: frozenset[int],
) -> bool:
    if token_id in special_ids:
        return True
    is_special_token = getattr(tokenizer, "is_special_token", None)
    return callable(is_special_token) and bool(is_special_token(token_id))


def compute_bpb(
    logprobs_list: list[tinker.TensorData],
    weights_list: list[tinker.TensorData],
    target_tokens_list: list[tinker.TensorData],
    tokenizer: Tokenizer,
) -> float:
    """Compute bits-per-byte (BPB) across a batch: a tokenizer-independent NLL.

    Per-token mean NLL (:func:`compute_mean_nll`) is not comparable across
    models that use different tokenizers: a coarser tokenizer packs more text
    into each token (higher nats/token) while a finer one spreads it over more
    tokens (lower nats/token), even at equal modeling quality. Bits-per-byte
    removes this dependence by dividing the *total* log-loss (converted to bits)
    by the number of UTF-8 bytes of the target text::

        bpb = -sum(logprob_i for i in counted) / (ln(2) * bytes(counted tokens))

    A token is *counted* iff it is trained (``weight > 0``) and is not a special
    token (per ``tokenizer.all_special_ids`` or ``tokenizer.is_special_token``,
    when available). The same mask drives both the numerator and the byte
    denominator, so they always cover the identical span.

    Two properties matter:

    * Weights are used only as a ``> 0`` mask, not as multipliers, so the total
      nats stay correct even when weights are normalized per example
      (``reduction="mean"``, the SFT default, where a datum's weights sum to 1.0
      instead of being 0/1).
    * Special / structural tokens (e.g. end-of-turn markers like ``<|im_end|>``
      or ``<|eot_id|>``) are excluded from *both* sides. They carry no
      natural-language bytes and their number varies by chat template, so
      counting their NLL while dropping their bytes would bias BPB — worst for
      short completions — and break comparability across templates.

    The denominator counts the UTF-8 bytes of the decoded counted tokens, fixed
    by the raw text rather than by the tokenization; combined with the matched
    numerator this yields a proper compression rate comparable across
    tokenizers. (If a tokenizer exposes no special-token surface, no tokens are
    treated as special, but both sides still share the same mask and stay
    consistent.)

    Args:
        logprobs_list (list[tinker.TensorData]): Per-token log-probabilities,
            one entry per datum in the batch.
        weights_list (list[tinker.TensorData]): Per-token loss weights aligned
            with ``logprobs_list``.
        target_tokens_list (list[tinker.TensorData]): Per-token target IDs
            (``loss_fn_inputs["target_tokens"]``) aligned with ``weights_list``,
            used to recover the target text for the byte count.
        tokenizer (Tokenizer): Tokenizer used to decode target tokens to bytes.

    Returns:
        float: Bits per byte, or ``nan`` if the counted target has zero bytes.
    """
    special_ids = _special_token_ids(tokenizer)
    total_nll_nats = 0.0
    total_bytes = 0

    for logprobs, weights, target_tokens in zip(
        logprobs_list, weights_list, target_tokens_list, strict=True
    ):
        token_ids = [int(t) for t in target_tokens.data]
        # A token contributes iff it is trained (weight > 0) and not special.
        # This single mask is used for both the numerator and the byte
        # denominator, guaranteeing they cover the identical span.
        counted = [
            weight > 0 and not _is_special_token(token_id, tokenizer, special_ids)
            for weight, token_id in zip(weights.data, token_ids, strict=True)
        ]
        mask = torch.tensor(counted, dtype=torch.bool)
        total_nll_nats += float(-logprobs.to_torch()[mask].sum())
        total_bytes += _counted_byte_count(token_ids, counted, tokenizer)

    if total_bytes == 0:
        logger.warning("No target bytes found for BPB computation")
        return float("nan")

    return float(total_nll_nats / (math.log(2) * total_bytes))


def create_rightshifted_model_input_and_leftshifted_targets(
    chunks: list[tinker.ModelInputChunk],
) -> tuple[tinker.ModelInput, list[int]]:
    """Create right-shifted inputs and left-shifted target tokens from a chunk sequence.

    Given the full sequence of model-input chunks, produce:

    * **inputs** -- all chunks with the last token removed (retains images and audio).
    * **targets** -- all token IDs with the first token removed (image and audio
      positions are represented as ``0``).

    This implements the standard next-token-prediction shift used for causal
    language-model training.

    Args:
        chunks (list[tinker.ModelInputChunk]): Sequence of text, image, and audio
            chunks. The last chunk must be an ``EncodedTextChunk``.

    Returns:
        tuple[tinker.ModelInput, list[int]]: A ``(model_input, target_tokens)``
        pair where ``model_input`` has length ``N-1`` and ``target_tokens`` is
        a list of ``N-1`` integer token IDs.

    Raises:
        DataValidationError: If the sequence does not end in text or has
            fewer than two tokens.
    """
    last_chunk = chunks[-1] if chunks else None
    if not isinstance(last_chunk, tinker.types.EncodedTextChunk):
        raise DataValidationError(
            "The sequence must end with a text token for next-token prediction."
        )

    total_length = sum(c.length for c in chunks)
    if total_length < 2:
        raise DataValidationError("need at least 2 tokens for input/target split")

    # Build input chunks: all but last, then append truncated last chunk
    input_chunks: list[tinker.ModelInputChunk] = list(chunks[:-1])
    if last_chunk.length > 1:
        input_chunks.append(tinker.types.EncodedTextChunk(tokens=last_chunk.tokens[:-1]))

    # Build target tokens: collect all tokens, then slice off first
    all_tokens: list[int] = []
    for chunk in chunks:
        if isinstance(chunk, tinker.types.EncodedTextChunk):
            all_tokens.extend(chunk.tokens)
        else:
            all_tokens.extend([0] * chunk.length)
    target_tokens = all_tokens[1:]

    return tinker.ModelInput(chunks=input_chunks), target_tokens


def datum_from_model_input_weights(
    model_input: tinker.ModelInput,
    weights: torch.Tensor,
    max_length: int | None = None,
    reduction: Literal["none", "mean"] = "none",
) -> tinker.Datum:
    """Create a training Datum from a ModelInput and per-token weights tensor.

    Performs ``max_length`` truncation and next-token slicing to produce the
    input / target pair consumed by the cross-entropy loss function.  Text
    chunks can be partially truncated. Image and audio chunks are discarded
    whole if they would exceed ``max_length`` or leave no text after them.

    Args:
        model_input (tinker.ModelInput): The model input containing a sequence
            of text, image, and audio chunks.
        weights (torch.Tensor): 1-D float tensor of per-token loss weights,
            aligned with ``model_input.length``.
        max_length (int | None): Optional maximum sequence length.  If
            provided, the input is truncated from the right to fit.
        reduction (Literal["none", "mean"]): How to reduce per-token loss
            weights after slicing.  ``"none"`` preserves raw weights
            (token-sum loss).  ``"mean"`` normalizes weights to sum to 1.0
            per example (token-mean loss), making gradient magnitudes
            consistent across variable-length sequences.
            Defaults to ``"none"``.

    Returns:
        tinker.Datum: A datum whose ``model_input`` holds the right-shifted
        input tokens and whose ``loss_fn_inputs`` contains ``"weights"`` and
        ``"target_tokens"`` ``TensorData`` entries.

    Raises:
        DataValidationError: If truncation leaves no text target or fewer
            than two tokens.

    Example::

        from tinker_cookbook.supervised.common import datum_from_model_input_weights

        datum = datum_from_model_input_weights(model_input, weights, max_length=2048)
        datum = datum_from_model_input_weights(
            model_input, weights, max_length=2048, reduction="mean",
        )
    """

    model_input_chunks = list(model_input.chunks)

    # Truncate to max_length by popping from end
    if max_length is not None:
        total_length = sum(chunk.length for chunk in model_input_chunks)

        while total_length > max_length and model_input_chunks:
            last = model_input_chunks[-1]
            if isinstance(last, tinker.types.EncodedTextChunk):
                overflow = total_length - max_length
                if overflow < last.length:
                    # Partial truncation of text chunk
                    model_input_chunks[-1] = tinker.types.EncodedTextChunk(
                        tokens=list(last.tokens[:-overflow])
                    )
                    total_length = max_length
                else:
                    # Remove entire text chunk
                    model_input_chunks.pop()
                    total_length -= last.length
            else:
                # Image and audio chunks must be removed entirely.
                model_input_chunks.pop()
                total_length -= last.length

    # Empty text chunks can appear when a renderer emits a header for an empty
    # assistant message. They have no targets/weights, but a trailing empty
    # chunk would prevent the right-shift below from dropping the last real token.
    model_input_chunks = [
        chunk
        for chunk in model_input_chunks
        if not (isinstance(chunk, tinker.types.EncodedTextChunk) and chunk.length == 0)
    ]

    # The last target must be a text token, even when truncation ends exactly on a media boundary.
    while model_input_chunks and not isinstance(
        model_input_chunks[-1], tinker.types.EncodedTextChunk
    ):
        model_input_chunks.pop()

    input_model_input, target_tokens = create_rightshifted_model_input_and_leftshifted_targets(
        model_input_chunks
    )
    weights = weights[1 : len(target_tokens) + 1]

    # Apply weight reduction
    if reduction == "mean":
        total = float(weights.sum())
        if total > 0:
            weights = weights / total
        if "mean" not in _logged_reduction_modes:
            logger.info("Weight reduction: 'mean' (token-mean loss)")
            _logged_reduction_modes.add("mean")
    elif reduction != "none":
        raise ValueError(f"Unknown reduction mode: {reduction!r}")

    return tinker.Datum(
        model_input=input_model_input,
        loss_fn_inputs={
            "weights": tinker.TensorData(
                data=weights.tolist(),
                dtype="float32",
                shape=list(weights.shape),
            ),
            "target_tokens": tinker.TensorData(
                data=target_tokens,
                dtype="int64",
                shape=[len(target_tokens)],
            ),
        },
    )
