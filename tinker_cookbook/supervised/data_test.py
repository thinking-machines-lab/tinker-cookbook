from __future__ import annotations

from tinker_cookbook.renderers import Message, get_renderer
from tinker_cookbook.supervised.data import conversation_to_datum, conversation_to_datums
from tinker_cookbook.tokenizer_utils import get_tokenizer

_TWO_ASSISTANT_MESSAGES: list[Message] = [
    {"role": "user", "content": "Hello"},
    {"role": "assistant", "content": "Hi."},
    {"role": "assistant", "content": "How can I help?"},
]


def _tokenizer():
    return get_tokenizer("thinkingmachines/Inkling-2-Mini-Base")


def test_a_tml_renderers_renderer_gives_one_datum_per_sft_example() -> None:
    renderer = get_renderer("inkling2_role_colon", _tokenizer())

    datums = conversation_to_datums(_TWO_ASSISTANT_MESSAGES, renderer, max_length=None)

    assert len(datums) == len(renderer.build_supervised_examples(_TWO_ASSISTANT_MESSAGES)) == 2


def test_a_python_renderer_keeps_one_datum() -> None:
    renderer = get_renderer("role_colon", _tokenizer())

    [datum] = conversation_to_datums(_TWO_ASSISTANT_MESSAGES, renderer, max_length=None)

    expected = conversation_to_datum(_TWO_ASSISTANT_MESSAGES, renderer, max_length=None)
    assert datum.model_input.to_ints() == expected.model_input.to_ints()
    for key in ("target_tokens", "weights"):
        assert datum.loss_fn_inputs[key].data == expected.loss_fn_inputs[key].data
