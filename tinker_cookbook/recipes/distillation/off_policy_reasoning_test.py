from tml_renderers import renderers

from tinker_cookbook.messages import TrainOnWhat
from tinker_cookbook.recipes.distillation.off_policy_reasoning import _row_datums, _split_reply


def test_split_reply_on_real_row_shapes():
    # OpenThoughts3 opens with "<think> ".
    finished = "<think> Okay, 2+2.\n</think>\n\nThe answer is 4."
    assert _split_reply(finished) == ("Okay, 2+2.", "The answer is 4.")
    assert _split_reply("<think> Okay, let me think about") == ("Okay, let me think about", None)


def test_a_think_block_that_closes_twice_yields_no_datum():
    question = {"from": "human", "value": "What is 2+2?"}
    for reply in (
        "<think> Okay.\n</think>\n\nWait.\n</think>\n\nThe answer is 4.",
        "<think> Okay.\n</think> Wait, let me check again",
    ):
        row = {"conversations": [question, {"from": "gpt", "value": reply}]}
        assert _row_datums(row, renderers.Qwen35(), 16384, TrainOnWhat.ALL_ASSISTANT_MESSAGES) == []


def test_a_cut_off_trace_continues_the_reasoning_block_of_each_format():
    question = {"from": "human", "value": "What is 2+2?"}
    row = {"conversations": [question, {"from": "gpt", "value": "<think> Okay, two plus two"}]}
    for renderer in (renderers.Qwen35(), renderers.Inkling2()):
        [datum] = _row_datums(row, renderer, None, TrainOnWhat.ALL_ASSISTANT_MESSAGES)
        tokens = datum.model_input.to_ints() + [int(datum.loss_fn_inputs["target_tokens"].data[-1])]
        weights = datum.loss_fn_inputs["weights"].data
        trained = tokens[len(tokens) - sum(1 for w in weights if w > 0) :]
        text = renderer.tokenizer.decode(trained)
        assert text.endswith("Okay, two plus two")
        if isinstance(renderer, renderers.Inkling2):
            assert text.startswith("<|message_model|><|content_thinking|>")
        else:
            assert text == "Okay, two plus two"
