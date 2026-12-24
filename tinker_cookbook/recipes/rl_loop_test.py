"""Run both introductory RL loops offline with a fixed two-completion group."""

import runpy
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock

import datasets
import numpy as np
import pytest
import tinker

Example = Literal["stable_reinforce", "gspo", "tutorial"]


def _sequence(name: str, tokens: list[int], logprobs: list[float]) -> tinker.SampledSequence:
    return tinker.SampledSequence(
        stop_reason="stop",
        sequence_id=name,
        tokens_np=np.array(tokens, dtype=np.int32),
        logprobs_np=np.array(logprobs, dtype=np.float32),
    )


async def _run_group(
    example: Example, first: tinker.SampledSequence, monkeypatch: pytest.MonkeyPatch
) -> list[tinker.Datum]:
    response = tinker.SampleResponse(
        sequences=[first, _sequence("correct", [4, 5, 6], [-0.25, -0.5, -1.0])]
    )
    renderer = Mock()
    renderer.build_generation_prompt.return_value = tinker.ModelInput.from_ints([1, 2, 3])
    renderer.get_stop_sequences.return_value = [6]
    renderer.parse_response.side_effect = lambda tokens: (
        {"role": "assistant", "content": r"\boxed{2}" if tokens == [4, 5, 6] else ""},
        True,
    )
    rows = datasets.Dataset.from_dict({"question": ["1 + 1?"], "answer": ["#### 2"]})
    client = Mock()
    sampler = Mock()
    service = Mock()
    monkeypatch.setattr(tinker, "ServiceClient", Mock(return_value=service))
    if example != "tutorial":
        pytest.importorskip("pylatexenc")
        from tinker_cookbook.recipes import rl_loop

        service.create_lora_training_client.return_value.result.return_value = client
        client.save_weights_and_get_sampling_client.return_value.result.return_value = sampler
        client.optim_step.return_value.result.return_value.metrics = {}
        sampler.sample.return_value.result.return_value = response
        monkeypatch.setattr(rl_loop, "get_tokenizer", Mock())
        monkeypatch.setattr(rl_loop.renderers, "get_renderer", Mock(return_value=renderer))
        monkeypatch.setattr(rl_loop, "checkpoint_utils", Mock(get_last_checkpoint=lambda _: None))
        monkeypatch.setattr(rl_loop, "ml_log", Mock())
        monkeypatch.setattr(
            datasets, "load_dataset", lambda *_: datasets.DatasetDict({"train": rows})
        )
        rl_loop.main(rl_loop.Config(batch_size=1, group_size=2, loss_fn=example))
    else:
        pytest.importorskip("marimo")
        notebook = Path(__file__).resolve().parents[2] / "tutorials/104_first_rl.py"
        train = runpy.run_path(str(notebook))["train"]
        client.save_weights_and_get_sampling_client = AsyncMock(return_value=sampler)
        sampler.sample.return_value.coroutine = AsyncMock(return_value=response)
        client.forward_backward = AsyncMock()
        client.optim_step = AsyncMock()
        await train.run(
            training_client=client,
            renderer=renderer,
            train_data=Mock(select=Mock(return_value=rows)),
            fewshot_prefix=[],
            question_suffix="",
            extract_gsm8k_answer=lambda _: "2",
            sampling_params=None,
            adam_params=None,
        )
    return client.forward_backward.call_args.args[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("example", ["stable_reinforce", "gspo", "tutorial"])
async def test_single_token_in_mixed_group(example: Example, monkeypatch: pytest.MonkeyPatch):
    short, long = await _run_group(example, _sequence("eos", [6], [-2.0]), monkeypatch)

    # Inspect physical chunks: flattening alone would hide an empty final chunk.
    assert short.model_input.chunks == [tinker.EncodedTextChunk(tokens=[1, 2, 3])]
    assert short.loss_fn_inputs["target_tokens"].data == [0, 0, 6]
    assert short.loss_fn_inputs["logprobs"].data == [0, 0, -2.0]
    assert short.loss_fn_inputs["advantages"].data == [0, 0, -0.5]
    assert long.model_input.to_ints() == [1, 2, 3, 4, 5]
    assert long.loss_fn_inputs["target_tokens"].data == [0, 0, 4, 5, 6]
    assert long.loss_fn_inputs["logprobs"].data == [0, 0, -0.25, -0.5, -1.0]
    assert long.loss_fn_inputs["advantages"].data == [0, 0, 0.5, 0.5, 0.5]
    if example == "gspo":
        assert short.loss_fn_inputs["sequence_ratio_mask"].data == [0, 0, 1]
        assert long.loss_fn_inputs["sequence_ratio_mask"].data == [0, 0, 1, 1, 1]
    elif example == "stable_reinforce":
        assert short.loss_fn_input_spans == [
            tinker.PromptProvenanceSpan(sequence_id="eos", offset=1, length=2),
            tinker.SampledProvenanceSpan(sequence_id="eos", length=1),
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("example", ["stable_reinforce", "tutorial"])
async def test_empty_completion_rejected(example: Example, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(BaseException) as exc:
        await _run_group(example, _sequence("empty", [], []), monkeypatch)
    # Marimo wraps cell errors in a direct subclass of BaseException.
    error = exc.value.__cause__ or exc.value
    assert isinstance(error, ValueError)
    assert "at least one token" in str(error)
