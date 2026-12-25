from __future__ import annotations

from typing import cast

import pytest
import tinker
from PIL import Image

from tinker_cookbook.renderers import Message, get_renderer
from tinker_cookbook.renderers._legacy import get_tokenizer
from tinker_cookbook.renderers.base import ImagePart, ParseTermination, TextPart, TrainOnWhat
from tinker_cookbook.renderers.inkling2_role_colon import Inkling2RoleColonRenderer
from tinker_cookbook.renderers.role_colon import RoleColonRenderer

MODEL = "thinkingmachines/Inkling-2-Mini-Base:peft:262144"


def _renderer() -> Inkling2RoleColonRenderer:
    return cast(
        Inkling2RoleColonRenderer, get_renderer("inkling2_role_colon", get_tokenizer(MODEL))
    )


def test_generation_prompt_matches_role_colon_without_bos() -> None:
    renderer = _renderer()
    messages = [Message(role="system", content="Be brief."), Message(role="user", content="hi")]

    prompt = renderer.build_generation_prompt(messages).to_ints()

    assert prompt == renderer.tokenizer.encode("System: Be brief.\n\nUser: hi\n\nAssistant:")
    assert (
        prompt == RoleColonRenderer(renderer.tokenizer).build_generation_prompt(messages).to_ints()
    )
    assert renderer.get_stop_sequences() == ["\n\nUser:"]


def test_prefill_continues_the_assistant_turn_like_role_colon() -> None:
    renderer = _renderer()
    messages = [Message(role="user", content="Write a haiku")]

    prompt = renderer.build_generation_prompt(messages, prefill=" Autumn moon").to_ints()

    assert renderer.tokenizer.decode(prompt) == "User: Write a haiku\n\nAssistant: Autumn moon"
    role_colon = RoleColonRenderer(renderer.tokenizer)
    assert prompt == role_colon.build_generation_prompt(messages, prefill=" Autumn moon").to_ints()


def test_an_image_renders_in_place_inside_its_turn() -> None:
    renderer = _renderer()
    image = Image.new("RGB", (120, 80), (30, 200, 120))
    messages = [
        Message(
            role="user",
            content=[
                ImagePart(type="image", image=image),
                TextPart(type="text", text="What is this?"),
            ],
        )
    ]

    chunks = renderer.build_generation_prompt(messages).chunks

    images = [i for i, chunk in enumerate(chunks) if isinstance(chunk, tinker.types.ImageChunk)]
    assert len(images) == 1
    image_chunk = cast(tinker.types.ImageChunk, chunks[images[0]])
    assert image_chunk.expected_tokens == 3 * 2

    before = tinker.ModelInput(chunks=chunks[: images[0]]).to_ints()
    after = tinker.ModelInput(chunks=chunks[images[0] + 1 :]).to_ints()
    assert renderer.tokenizer.decode(before) == "User: "
    assert renderer.tokenizer.decode(after) == "What is this?\n\nAssistant:"


def test_every_sampled_turn_trains_its_whole_stop() -> None:
    renderer = _renderer()
    messages = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi"),
        Message(role="user", content="Bye"),
        Message(role="assistant", content="Goodbye"),
    ]

    model_input, weights = renderer.build_supervised_example(
        messages, TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )

    trained = [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]
    assert renderer.tokenizer.decode(trained) == " Hi\n\nUser: Goodbye\n\nUser:"


@pytest.mark.parametrize(
    ("text", "ends_with_eos", "termination", "content"),
    [
        (" hello\n\nUser:", False, ParseTermination.STOP_SEQUENCE, "hello"),
        (" hello", True, ParseTermination.EOS, "hello"),
        (" hello", False, ParseTermination.MALFORMED, "hello"),
        (" hello\n\nUser:", True, ParseTermination.MALFORMED, " hello\n\nUser:<|endoftext|>"),
        ("\n\nUser:", False, ParseTermination.STOP_SEQUENCE, ""),
        (" \n\nUser:", False, ParseTermination.STOP_SEQUENCE, ""),
        ("\n\nUser::", False, ParseTermination.STOP_SEQUENCE, ""),
        ("", True, ParseTermination.EOS, ""),
    ],
)
def test_parse_response_ends_as_role_colon_does(
    text: str, ends_with_eos: bool, termination: ParseTermination, content: str
) -> None:
    renderer = _renderer()
    eos = renderer.tokenizer.eos_token_id
    assert isinstance(eos, int)
    response = renderer.tokenizer.encode(text) + ([eos] if ends_with_eos else [])

    message, parsed_termination = renderer.parse_response(response)

    assert (message["content"], parsed_termination) == (content, termination)
    assert RoleColonRenderer(renderer.tokenizer).parse_response(response)[1] == termination
