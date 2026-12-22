"""Sample decisions with the ``tml-inference`` SDK, for models served on Tinker Serving.

:func:`generate_decision` scores a rendered decision as
:func:`~tinker_cookbook.recipes.decisions.sample_decision` does, through a
``tml_inference.InferenceClient`` instead of a ``tinker.SamplingClient``.
"""

from __future__ import annotations

import numpy as np
import torch

try:
    from tml_inference import InferenceClient
except ImportError:
    raise ImportError(
        "tml-inference is required to sample decisions with an InferenceClient. "
        "Install it with: uv pip install 'tinker-cookbook[tml-inference] @ "
        "git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'"
    ) from None

# tml-inference has no public way to make a sparse tensor except from a dense one, which
# would allocate prompt length x choices cells to request one row.
from tml_inference._types._tensor import SparseCsrEncoding
from tml_inference.events import PrefillResponseEvent
from tml_inference.framework import ModelIdentifier, TensorData2D
from tml_inference.generate import (
    GenerateHandle,
    GenerateInput,
    GenerateParams,
    GeneratePrefillResponse,
    GeneratePrompt,
    GenerateResponseOptions,
    PromptTargetTokenOptions,
)

from tinker_cookbook.recipes.decisions.decision import DecisionRendering


async def generate_decision(
    inference_client: InferenceClient, model: ModelIdentifier, rendering: DecisionRendering
) -> dict[str, float]:
    """The probability of each label of a rendered decision, in choice order.

    One ``generate`` request, read only until its prefill response arrives; ``asyncio.gather``
    calls to batch. The probabilities are a softmax over the labels' tokens at the answer
    position. ``model`` must be the model the decision was rendered for.
    """
    handle = inference_client.generate(
        GenerateInput(
            model=model,
            prompt=GeneratePrompt.from_token_ids(rendering.tokens),
            generation_params=GenerateParams(max_tokens=1),
            response_options=GenerateResponseOptions(
                prompt_target_tokens=PromptTargetTokenOptions(
                    target_token_ids=_target_token_ids(rendering)
                )
            ),
        )
    )
    prefill = await _prefill_response(handle)
    logprobs = prefill.prompt_target_token_logprobs
    if logprobs is None:
        raise RuntimeError("The prefill response did not include prompt_target_token_logprobs.")
    probabilities = torch.softmax(_label_logprobs(logprobs, rendering), dim=0).tolist()
    return dict(zip(rendering.labels, probabilities, strict=True))


async def _prefill_response(handle: GenerateHandle) -> GeneratePrefillResponse:
    """The generation's prefill response, without waiting for its output: leaving the event
    stream closes it, which cancels the rest of the generation."""
    async with handle.event_stream() as events:
        async for event in events:
            match event.payload:
                case PrefillResponseEvent(prefill=prefill):
                    return prefill
                case _:
                    pass
    raise RuntimeError("The generation ended without a prefill response.")


def _label_logprobs(logprobs: TensorData2D[float], rendering: DecisionRendering) -> torch.Tensor:
    """The labels' logprobs at the answer position, in label order."""
    # TODO: Read the stored values through tml-inference's public API once it exposes them.
    # to_torch() on a sparse tensor would allocate prompt length x choices cells to read one row.
    encoding = logprobs._encoding
    if isinstance(encoding, SparseCsrEncoding):
        # A sparse response stores only the requested targets, as little-endian float32.
        return torch.tensor(np.frombuffer(encoding._data, dtype="<f4"))
    return logprobs.to_torch()[rendering.choice_pos - 1]


def _target_token_ids(rendering: DecisionRendering) -> TensorData2D[int]:
    """The labels' tokens at the answer position, in label order, and no target anywhere
    else, as a sparse tensor that stores only those tokens."""
    labels = rendering.labels
    num_labels = len(labels)
    # Row i of the targets scores prompt position i + 1.
    row_offsets = [0] * rendering.choice_pos
    row_offsets.extend([num_labels] * (len(rendering.tokens) - rendering.choice_pos))
    # The stored values are little-endian int64.
    label_token_ids = np.array([rendering.label_tokens[label] for label in labels], dtype="<i8")
    return TensorData2D(
        encoding=SparseCsrEncoding(
            values_bytes=label_token_ids.tobytes(),
            crow_indices=row_offsets,
            col_indices=list(range(num_labels)),
        ),
        dtype="int64",
        shape=(len(rendering.tokens) - 1, num_labels),
    )
