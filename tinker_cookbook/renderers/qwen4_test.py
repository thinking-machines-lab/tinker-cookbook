from __future__ import annotations

import json
from importlib import import_module
from typing import Any, cast

import pytest

from tinker_cookbook.renderers import Message, TextPart, ThinkingPart, ToolCall, get_renderer
from tinker_cookbook.renderers._legacy import SupportsTmlTokenizer, get_tokenizer
from tinker_cookbook.renderers.base import ParseTermination
from tinker_cookbook.renderers.qwen4 import Qwen4Renderer
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

MODEL = "Qwen/Qwen4-35B-A3B"


def _renderer(name: str = "qwen4_high_reasoning") -> Qwen4Renderer:
    return cast(Qwen4Renderer, get_renderer(name, get_tokenizer(MODEL)))


def _messages() -> list[Message]:
    return [
        Message(role="system", content="You are concise."),
        Message(role="user", content="Say hello."),
        Message(
            role="assistant",
            content=[
                ThinkingPart(type="thinking", thinking="Greet back."),
                TextPart(type="text", text="Hello."),
            ],
        ),
    ]


def _decode(renderer: Qwen4Renderer, tokens: list[int]) -> str:
    text = renderer.tokenizer.decode(tokens)
    assert isinstance(text, str)
    return text


def _completion(renderer: Qwen4Renderer, messages: list[Message]) -> list[int]:
    """Return the tokens the model samples after the generation prompt for ``messages``."""
    prompt_len = len(renderer.build_generation_prompt(messages[:-1]).to_ints())
    supervised_input, _ = renderer.build_supervised_example(messages)
    return supervised_input.to_ints()[prompt_len:]


@pytest.mark.parametrize("model_name", [MODEL, f"{MODEL}:peft:262144"])
def test_qwen4_models_use_the_wheel_tokenizer(model_name: str) -> None:
    tokenizer = get_tokenizer(model_name)

    assert isinstance(tokenizer, SupportsTmlTokenizer)
    qwen4_tokenizer = import_module("tml_renderers.tokenizers").Qwen4Tokenizer
    assert isinstance(tokenizer.tml_tokenizer, qwen4_tokenizer)


@pytest.mark.parametrize(
    ("name", "wheel_preset", "effort"),
    [
        ("qwen4_high_reasoning", "__call__", "high"),
        ("qwen4_xhigh_reasoning", "xhigh", "xhigh"),
        ("qwen4_low_reasoning", "low", "low"),
        ("qwen4_disable_thinking", "disable_thinking", "off"),
        ("qwen4_strip_thinking_history", "strip_thinking_history", "high"),
    ],
)
def test_generation_prompt_matches_the_wheel(name: str, wheel_preset: str, effort: str) -> None:
    wheel_class = import_module("tml_renderers.renderers").Qwen4
    wheel = wheel_class() if wheel_preset == "__call__" else getattr(wheel_class, wheel_preset)()
    renderer = _renderer(name)
    prompt = _messages()[:2]
    spans, _ = wheel.render_for_completion(tinker_messages_to_message_list(prompt))
    expected = import_module("tml_renderers.tinker").token_spans_to_tinker_model_input(spans)

    actual = renderer.build_generation_prompt(prompt)
    assert actual.to_ints() == expected.to_ints()
    # The effort sentence is its own system turn, ahead of the caller's system message.
    text = _decode(renderer, actual.to_ints())
    assert text.startswith(
        f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        "<|im_start|>system\nYou are concise.<|im_end|>\n"
    )


@pytest.mark.parametrize(
    ("name", "keeps_reasoning"),
    [("qwen4_high_reasoning", True), ("qwen4_strip_thinking_history", False)],
)
def test_strip_thinking_history_drops_reasoning_before_a_later_user_message(
    name: str, keeps_reasoning: bool
) -> None:
    renderer = _renderer(name)
    history = [*_messages(), Message(role="user", content="Again.")]

    text = _decode(renderer, renderer.build_generation_prompt(history).to_ints())

    assert ("Greet back." in text) == keeps_reasoning


def test_supervised_example_writes_thinking_without_newlines() -> None:
    renderer = _renderer()

    prompt_ints = renderer.build_generation_prompt(_messages()[:2]).to_ints()
    supervised_input, weights = renderer.build_supervised_example(_messages())

    assert supervised_input.to_ints()[: len(prompt_ints)] == prompt_ints
    assert float(weights[: len(prompt_ints)].sum()) == 0
    assert float(weights.sum()) > 0
    text = _decode(renderer, supervised_input.to_ints())
    assert "<|im_start|>assistant\n<think>Greet back.</think>Hello.<|im_end|>" in text


def test_parse_response_round_trips_a_sampled_turn() -> None:
    renderer = _renderer()

    message, termination = renderer.parse_response(_completion(renderer, _messages()))

    assert termination == ParseTermination.STOP_SEQUENCE
    content = message["content"]
    assert isinstance(content, list)
    assert [(part["type"], part.get("thinking") or part.get("text")) for part in content] == [
        ("thinking", "Greet back."),
        ("text", "Hello."),
    ]


def test_parse_response_returns_malformed_for_truncated_output() -> None:
    renderer = _renderer()
    completion = _completion(renderer, _messages())

    for cut in range(1, len(completion)):
        _message, termination = renderer.parse_response(completion[:cut])
        assert termination == ParseTermination.MALFORMED


def _weather_call(city: str, call_id: str) -> ToolCall:
    return ToolCall(
        function=ToolCall.FunctionBody(name="get_weather", arguments=json.dumps({"city": city})),
        id=call_id,
    )


def test_tool_calls_round_trip_and_each_result_is_its_own_tool_turn() -> None:
    renderer = _renderer()
    prefix = renderer.create_conversation_prefix_with_tools(
        [
            {
                "name": "get_weather",
                "description": "Get weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ]
    )
    calls = [_weather_call("Paris", "call_1"), _weather_call("Rome", "call_2")]
    messages = prefix + [
        Message(role="user", content="Weather in Paris and Rome?"),
        Message(role="assistant", content="", tool_calls=calls),
    ]

    message, termination = renderer.parse_response(_completion(renderer, messages))
    assert termination == ParseTermination.STOP_SEQUENCE
    tool_calls = cast(Any, message.get("tool_calls"))
    assert [(c.function.name, json.loads(c.function.arguments)) for c in tool_calls] == [
        ("get_weather", {"city": "Paris"}),
        ("get_weather", {"city": "Rome"}),
    ]

    # Qwen3.5 puts every result in one user turn; Qwen4 gives each result a tool turn.
    history = messages + [
        Message(role="tool", content="sunny", tool_call_id="call_1"),
        Message(role="tool", content="rain", tool_call_id="call_2"),
    ]
    prompt = _decode(renderer, renderer.build_generation_prompt(history).to_ints())
    assert prompt.endswith(
        "<|im_start|>tool\nsunny\n<|im_end|>\n<|im_start|>tool\nrain\n<|im_end|>\n"
        "<|im_start|>assistant\n<think>"
    )


def test_qwen4_rejects_another_tokenizer() -> None:
    with pytest.raises(TypeError, match="Qwen4 tokenizer"):
        Qwen4Renderer(get_tokenizer("thinkingmachines/Inkling"))
