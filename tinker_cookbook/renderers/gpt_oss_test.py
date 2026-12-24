"""Tests specific to GptOss renderer (parse_response, tool calls, channel parsing)."""

import pytest

from tinker_cookbook.renderers import (
    TextPart,
    ThinkingPart,
    get_text_content,
)
from tinker_cookbook.renderers.base import (
    UNTERMINATED_TOOL_BLOCK_ERROR,
    Message,
    ParseTermination,
    classify_parse_failure,
)
from tinker_cookbook.renderers._legacy import get_tokenizer
from tinker_cookbook.renderers.gpt_oss import GptOssRenderer

# =============================================================================
# GptOss parse_response Tests
# =============================================================================


def test_gptoss_parse_response_extracts_thinking():
    """Test GptOssRenderer.parse_response extracts analysis channel as thinking."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    # GptOss format: analysis channel then final channel
    response_str = "<|channel|>analysis<|message|>Let me think about this.<|end|><|start|>assistant<|channel|>final<|message|>The answer is 42.<|return|>"
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    content = message["content"]
    assert isinstance(content, list)

    thinking_parts = [p for p in content if p["type"] == "thinking"]
    text_parts = [p for p in content if p["type"] == "text"]

    assert len(thinking_parts) == 1
    assert thinking_parts[0]["thinking"] == "Let me think about this."
    assert len(text_parts) == 1
    assert text_parts[0]["text"] == "The answer is 42."


def test_gptoss_parse_response_multiple_analysis():
    """Test GptOssRenderer.parse_response handles multiple analysis messages."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = "<|channel|>analysis<|message|>First thought.<|end|><|start|>assistant<|channel|>analysis<|message|>Second thought.<|end|><|start|>assistant<|channel|>final<|message|>Done.<|return|>"
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    content = message["content"]
    assert isinstance(content, list)
    assert len(content) == 3

    assert content[0] == ThinkingPart(type="thinking", thinking="First thought.")
    assert content[1] == ThinkingPart(type="thinking", thinking="Second thought.")
    assert content[2] == TextPart(type="text", text="Done.")


def test_gptoss_parse_response_final_only():
    """Test GptOssRenderer.parse_response with only final channel."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = "<|channel|>final<|message|>Simple answer.<|return|>"
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    content = message["content"]
    assert isinstance(content, list)
    assert len(content) == 1
    assert content[0] == TextPart(type="text", text="Simple answer.")


def test_gptoss_parse_response_no_channels():
    """Test GptOssRenderer.parse_response returns string when no channel markers."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = "Plain response without channels.<|return|>"
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    # No channel markers, so content stays as string
    assert isinstance(message["content"], str)
    assert message["content"] == "Plain response without channels."


def test_gptoss_parse_response_tool_call():
    """Test GptOssRenderer.parse_response extracts tool calls from commentary channel."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    # Tool call format: commentary channel with to=functions.name and <|call|> stop token
    response_str = '<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"location": "San Francisco"}<|call|>'
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    assert "tool_calls" in message
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0].function.name == "get_weather"
    assert '"location"' in message["tool_calls"][0].function.arguments


def test_gptoss_parse_response_tool_call_with_analysis():
    """Test GptOssRenderer.parse_response extracts both thinking and tool calls."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = '<|channel|>analysis<|message|>I need to check the weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"city": "NYC"}<|call|>'
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    content = message["content"]
    assert isinstance(content, list)

    # Should have thinking from analysis channel
    thinking_parts = [p for p in content if p["type"] == "thinking"]
    assert len(thinking_parts) >= 1
    assert "check the weather" in thinking_parts[0]["thinking"]

    # Should have tool call
    assert "tool_calls" in message
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0].function.name == "get_weather"


@pytest.mark.parametrize("payload", ["not valid json", '{"text":"to=functions.echo"'])
def test_gptoss_parse_response_invalid_tool_call_json(payload: str):
    """Test GptOssRenderer.parse_response handles invalid JSON in tool calls."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = (
        f"<|channel|>commentary to=functions.broken <|constrain|>json<|message|>{payload}<|call|>"
    )
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    assert "unparsed_tool_calls" in message
    assert len(message["unparsed_tool_calls"]) == 1
    assert "Invalid JSON" in message["unparsed_tool_calls"][0].error


def test_gptoss_parse_response_tool_call_recipient_before_channel():
    """Test GptOssRenderer.parse_response handles recipient before channel."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = '<|start|>assistant to=functions.get_weather<|channel|>commentary<|constrain|>json<|message|>{"location": "Tokyo"}<|call|>'
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    assert "tool_calls" in message
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0].function.name == "get_weather"


def test_gptoss_parse_response_commentary_preamble():
    """Test GptOssRenderer.parse_response keeps commentary preamble text."""
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")

    response_str = (
        "<|channel|>commentary<|message|>Checking now.<|end|>"
        '<|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{"location": "SF"}<|call|>'
    )
    response_tokens = tokenizer.encode(response_str, add_special_tokens=False)

    message, success = renderer.parse_response(response_tokens)

    assert success.is_clean
    content = message["content"]
    assert isinstance(content, list)
    assert len(content) == 1
    assert content[0] == TextPart(type="text", text="Checking now.")
    assert "tool_calls" in message and len(message["tool_calls"]) == 1


def _parse_response(response: str) -> tuple[Message, ParseTermination]:
    tokenizer = get_tokenizer("openai/gpt-oss-20b")
    return GptOssRenderer(tokenizer).parse_response(
        tokenizer.encode(response, add_special_tokens=False)
    )


@pytest.mark.parametrize(
    "response, expected_text",
    [
        ("<|channel|>final<|message|>to=functions.echo<|return|>", "to=functions.echo"),
        (
            "<|channel|>analysis<|message|>Consider to=functions.echo.<|end|>"
            "<|start|>assistant<|channel|>final<|message|>42<|return|>",
            "42",
        ),
        ("Use to=functions.echo here.<|return|>", "Use to=functions.echo here."),
        ("to=functions.echo is a recipient.<|return|>", "to=functions.echo is a recipient."),
        ("<|channel|>final <|constrain|>functions.echo<|message|>{}<|return|>", "{}"),
    ],
)
def test_gptoss_text_without_recipient_header(response: str, expected_text: str):
    message, termination = _parse_response(response)

    assert classify_parse_failure(message, termination) is None
    assert "tool_calls" not in message
    assert get_text_content(message) == expected_text


def test_gptoss_recipient_in_preamble_and_arguments():
    arguments = '{"text":"to=functions.search"}'
    message, termination = _parse_response(
        "<|channel|>commentary<|message|>Using to=functions.echo.<|end|>\n"
        "<|start|>assistant to=functions.echo<|channel|>commentary <|constrain|>json"
        f"<|message|>{arguments}<|call|>"
    )

    assert classify_parse_failure(message, termination) is None
    assert get_text_content(message) == "Using to=functions.echo."
    assert "tool_calls" in message
    (call,) = message["tool_calls"]
    assert call.function.name == "echo"
    assert call.function.arguments == arguments


def test_gptoss_reports_each_incomplete_header_with_its_own_text():
    missing_marker = " to=functions.first<|channel|>commentary <|constrain|>json<|end|>"
    blank_body = "<|start|>assistant<|channel|>commentary to=functions.second<|message|>  <|end|>"
    final = "<|start|>assistant<|channel|>final<|message|>42<|return|>"
    message, termination = _parse_response(missing_marker + blank_body + final)

    assert termination.is_clean
    assert get_text_content(message) == "42"
    assert "tool_calls" not in message
    assert "unparsed_tool_calls" in message
    errors = message["unparsed_tool_calls"]
    assert [error.raw_text for error in errors] == [missing_marker, blank_body]
    assert all(error.error.startswith(UNTERMINATED_TOOL_BLOCK_ERROR) for error in errors)


@pytest.mark.parametrize(
    "incomplete",
    [
        " to=functions.first",
        " to=functions.first<|channel|>",
        " to=functions.first <|constrain|>json",
        " to=functions.first<|channel|>commentary",
    ],
)
def test_gptoss_incomplete_header_before_valid_call(incomplete: str):
    valid = "<|start|>assistant<|channel|>commentary to=functions.second<|message|>{}<|call|>"
    message, termination = _parse_response(incomplete + valid)

    assert termination.is_clean
    assert "tool_calls" in message
    assert [call.function.name for call in message["tool_calls"]] == ["second"]
    assert "unparsed_tool_calls" in message
    assert [error.raw_text for error in message["unparsed_tool_calls"]] == [incomplete]
