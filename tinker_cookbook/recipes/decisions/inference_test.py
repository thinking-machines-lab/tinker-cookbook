"""Unit tests for sampling decisions with ``tml-inference``; no API key."""

import math
from collections.abc import Callable, Sequence
from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("tml_inference")

from tml_inference.events import (
    GenerateEvent,
    GenerationStartedEvent,
    OutputEndedEvent,
    PrefillResponseEvent,
)
from tml_inference.framework import ModelIdentifier, TensorData2D
from tml_inference.generate import GeneratePrefillResponse, LengthStopReason, StopReason

from tinker_cookbook.recipes.decisions import DecisionRendering
from tinker_cookbook.recipes.decisions.inference import generate_decision

MODEL = ModelIdentifier.from_base_model("thinkingmachines/Inkling-2-Small:peft:262144:serving")

# Token id 0 is a label token on purpose: it must be requested like any other id.
RENDERING = DecisionRendering(
    tokens=list(range(100, 140)), choice_pos=39, label_tokens={"yes": 21, "no": 0}
)
ANSWER_ROW = 38


class FakeEventStream:
    """A generation's event stream that yields ``events`` and records what was read."""

    def __init__(self, events: Sequence[GenerateEvent]) -> None:
        self.unread = list(events)
        self.closed = False

    def __aiter__(self) -> "FakeEventStream":
        return self

    async def __anext__(self) -> GenerateEvent:
        if not self.unread:
            raise StopAsyncIteration
        return self.unread.pop(0)

    async def __aenter__(self) -> "FakeEventStream":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("to_response", [TensorData2D.from_torch_sparse, TensorData2D.from_torch])
async def test_generate_decision_scores_the_label_tokens_at_the_answer_position(
    to_response: Callable[[torch.Tensor], TensorData2D[float]],
) -> None:
    """A request that scored another position, or dropped a label's token, would still return
    plausible probabilities, so check both the request's targets and the label each returned
    score is given to. The scores may come back sparse or dense. They come with the prefill
    response, so the stream must be closed there instead of read to the end of the generation."""
    logprobs_T_K = torch.zeros((39, 2), dtype=torch.float32)
    # Unnormalized: the softmax is over the label tokens only.
    logprobs_T_K[ANSWER_ROW] = torch.tensor([math.log(0.03), math.log(0.01)])
    prefill = GeneratePrefillResponse(
        prompt_logprobs=None,
        prompt_topk_logprobs=None,
        prompt_target_token_logprobs=to_response(logprobs_T_K),
        prompt_alt_tokens=None,
    )
    output_ended = GenerateEvent(
        payload=OutputEndedEvent(stop_reason=StopReason(variant=LengthStopReason()))
    )
    stream = FakeEventStream(
        [
            GenerateEvent(payload=GenerationStartedEvent(debug_id="test")),
            GenerateEvent(payload=PrefillResponseEvent(prefill=prefill)),
            output_ended,
        ]
    )
    client = MagicMock()
    client.generate.return_value.event_stream.return_value = stream

    probabilities = await generate_decision(client, MODEL, RENDERING)

    assert list(probabilities) == ["yes", "no"]
    assert probabilities == pytest.approx({"yes": 0.75, "no": 0.25})
    assert stream.closed
    assert stream.unread == [output_ended]

    (generate_input,) = client.generate.call_args.args
    assert generate_input.model == MODEL
    assert generate_input.generation_params.max_tokens == 1
    target_ids_T_K = generate_input.response_options.prompt_target_tokens.target_token_ids
    expected_T_K = torch.full((39, 2), -1, dtype=torch.int64)
    expected_T_K[ANSWER_ROW] = torch.tensor([21, 0])
    assert torch.equal(target_ids_T_K.to_torch(pad_value=-1), expected_T_K)
