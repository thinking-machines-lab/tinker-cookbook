"""Tests for Qwen tool declaration format compatibility with HuggingFace.

These tests verify that Qwen-family renderers produce identical tool declarations
to HuggingFace's chat templates when using the tools parameter.
"""

import json
from collections.abc import Mapping, Sequence

import pytest
from transformers import AutoTokenizer

from tinker_cookbook.renderers import get_renderer
from tinker_cookbook.renderers._legacy import get_tokenizer
from tinker_cookbook.renderers.base import Message, ToolSpec, ensure_text
from tinker_cookbook.renderers.testing_utils import extract_token_ids

# Qwen3 models use JSON tool calls with OpenAI-style tool wrapper in tool declarations.
QWEN3_MODELS = [
    ("Qwen/Qwen3-8B", "qwen3"),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "qwen3_instruct"),
]

# Qwen3.5 models use XML tool calls and raw function specs in tool declarations.
# Qwen3.6 reuses the `qwen3_5` renderer (same tokenizer, special tokens, and chat
# template — see model_info.py), so we parametrize over both families to confirm
# the renderer-vs-HF parity holds for each.
QWEN3_5_MODELS = [
    ("Qwen/Qwen3.5-4B", "qwen3_5"),
    ("Qwen/Qwen3.5-4B", "qwen3_5_disable_thinking"),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5"),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking"),
]

# Qwen3.8 keeps the Qwen3.5 tool declaration and XML tool-call format, but has its
# own renderer family (reasoning-effort instructions, preserve-thinking default —
# see qwen3_8.py). The instruction sentence lands in the same system message as the
# tool declarations, so parity here also covers that interaction.
QWEN3_8_MODELS = [
    ("Qwen/Qwen3.8-27B", "qwen3_8_xhigh_reasoning"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_medium_reasoning"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_low_reasoning"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking"),
]

ALL_QWEN_MODELS = QWEN3_MODELS + QWEN3_5_MODELS + QWEN3_8_MODELS


def _hf_tools_for_model(
    model_name: str, tools_toolspec: list[ToolSpec]
) -> Sequence[Mapping[str, object]]:
    """Build the tools payload matching each model family's HF chat-template contract."""
    # Qwen3.5, Qwen3.6, and Qwen3.8 share the same tool-declaration template shape,
    # which is a pass-through for whatever tool dict it's handed. The cookbook renderer
    # emits the raw function spec, so the HF reference must receive the same raw shape.
    if "Qwen3.5" in model_name or "Qwen3.6" in model_name or "Qwen3.8" in model_name:
        return list(tools_toolspec)
    return [{"type": "function", "function": tool} for tool in tools_toolspec]


def _hf_template_kwargs(renderer_name: str) -> dict:
    """Return renderer-specific kwargs for HF apply_chat_template."""
    if renderer_name in ("qwen3_5_disable_thinking", "qwen3_8_disable_thinking"):
        return {"enable_thinking": False}
    if renderer_name == "qwen3_8_medium_reasoning":
        return {"reasoning_effort": "medium"}
    if renderer_name == "qwen3_8_low_reasoning":
        return {"reasoning_effort": "low"}
    return {}


@pytest.mark.parametrize("model_name,renderer_name", QWEN3_MODELS)
def test_qwen3_tool_json_formatting(model_name: str, renderer_name: str):
    """Test that Qwen3 tool JSON uses correct separators to match HF.

    HF's tojson filter uses:
    - separators=(', ', ': ') with spaces after colons/commas
    - No key sorting (preserves insertion order)
    """
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    # Tools with nested structure
    tools: list[ToolSpec] = [
        {
            "name": "search",
            "description": "Search the web",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "max_results": {"type": "integer", "description": "Max results"},
                },
                "required": ["query"],
            },
        }
    ]

    messages = renderer.create_conversation_prefix_with_tools(tools, "")
    system_msg = messages[0]
    content_str = ensure_text(system_msg["content"])

    # Extract the JSON from the <tools>...</tools> section
    start_marker = "<tools>\n"
    end_marker = "\n</tools>"
    start_idx = content_str.index(start_marker) + len(start_marker)
    end_idx = content_str.index(end_marker)
    tool_json_str = content_str[start_idx:end_idx]

    # Parse to verify it's valid JSON
    _ = json.loads(tool_json_str)

    # Re-serialize with HF-compatible settings (no sort_keys)
    expected_json = json.dumps(
        {"type": "function", "function": tools[0]},
        separators=(", ", ": "),
    )

    # Check formatting
    assert tool_json_str == expected_json, (
        f"JSON formatting doesn't match HF expectations.\n"
        f"Expected (HF format):\n{expected_json}\n\n"
        f"Got (cookbook):\n{tool_json_str}\n\n"
        f"Differences:\n"
        f"  - Separators: HF uses (', ', ': ') with spaces\n"
        f"  - Key order: HF preserves insertion order (no sorting)"
    )

    # Verify JSON uses spaces after colons
    assert '": ' in tool_json_str, "JSON should have space after colons"
    assert '", ' in tool_json_str, "JSON should have space after commas"


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_tool_declaration_matches_hf_tokens(model_name: str, renderer_name: str):
    """Test that tool declaration produces identical tokens to HuggingFace."""
    tokenizer = get_tokenizer(model_name)
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    # Define tools in ToolSpec format (what tinker-cookbook accepts)
    tools_toolspec: list[ToolSpec] = [
        {
            "name": "get_weather",
            "description": "Get current weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        }
    ]

    tools_for_hf = _hf_tools_for_model(model_name, tools_toolspec)

    messages_list: list[Message] = [{"role": "user", "content": "What's the weather in SF?"}]

    # Tinker-cookbook approach
    convo = renderer.create_conversation_prefix_with_tools(tools_toolspec, "") + messages_list
    cookbook_tokens = renderer.build_generation_prompt(convo).to_ints()

    # HuggingFace approach
    hf_tokens = hf_tokenizer.apply_chat_template(
        messages_list,
        tools=tools_for_hf,
        tokenize=True,
        add_generation_prompt=True,
        **_hf_template_kwargs(renderer_name),
    )

    hf_tokens_list = extract_token_ids(hf_tokens)

    assert cookbook_tokens == hf_tokens_list, (
        f"Token mismatch between cookbook and HF!\n"
        f"Cookbook tokens ({len(cookbook_tokens)}): {cookbook_tokens}\n"
        f"Cookbook string:\n{tokenizer.decode(cookbook_tokens)}\n\n"
        f"HF tokens ({len(hf_tokens_list)}): {hf_tokens_list}\n"
        f"HF string:\n{hf_tokenizer.decode(hf_tokens_list)}"
    )


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_tool_declaration_string_matches_hf(model_name: str, renderer_name: str):
    """Test that tool declaration produces identical string to HuggingFace."""
    tokenizer = get_tokenizer(model_name)
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    tools_toolspec: list[ToolSpec] = [
        {
            "name": "calculate",
            "description": "Perform calculation",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        }
    ]

    tools_for_hf = _hf_tools_for_model(model_name, tools_toolspec)
    messages_list: list[Message] = [{"role": "user", "content": "What is 2+2?"}]

    # Tinker-cookbook approach
    convo = renderer.create_conversation_prefix_with_tools(tools_toolspec, "") + messages_list
    cookbook_tokens = renderer.build_generation_prompt(convo).to_ints()
    cookbook_string = tokenizer.decode(cookbook_tokens)

    # HuggingFace approach
    hf_string = hf_tokenizer.apply_chat_template(
        messages_list,
        tools=tools_for_hf,
        tokenize=False,
        add_generation_prompt=True,
        **_hf_template_kwargs(renderer_name),
    )

    assert cookbook_string == hf_string, (
        f"String mismatch between cookbook and HF!\n"
        f"=== COOKBOOK ===\n{cookbook_string}\n\n"
        f"=== HF ===\n{hf_string}"
    )


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_multiple_tools(model_name: str, renderer_name: str):
    """Test that multiple tools are formatted correctly."""
    tokenizer = get_tokenizer(model_name)
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    tools_toolspec: list[ToolSpec] = [
        {
            "name": "get_weather",
            "description": "Get weather",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "name": "get_time",
            "description": "Get time",
            "parameters": {"type": "object", "properties": {}},
        },
    ]

    tools_for_hf = _hf_tools_for_model(model_name, tools_toolspec)
    messages_list: list[Message] = [{"role": "user", "content": "Hello"}]

    # Tinker-cookbook approach
    convo = renderer.create_conversation_prefix_with_tools(tools_toolspec, "") + messages_list
    cookbook_tokens = renderer.build_generation_prompt(convo).to_ints()

    # HuggingFace approach
    hf_tokens = hf_tokenizer.apply_chat_template(
        messages_list,
        tools=tools_for_hf,
        tokenize=True,
        add_generation_prompt=True,
        **_hf_template_kwargs(renderer_name),
    )

    hf_tokens_list = extract_token_ids(hf_tokens)

    assert cookbook_tokens == hf_tokens_list, (
        f"Token mismatch with multiple tools!\n"
        f"Cookbook: {tokenizer.decode(cookbook_tokens)}\n\n"
        f"HF: {hf_tokenizer.decode(hf_tokens_list)}"
    )


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_empty_tools_list(model_name: str, renderer_name: str):
    """Test that empty tools list doesn't include tool section."""
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    messages = renderer.create_conversation_prefix_with_tools([], "")

    # Should return a system message with just the default system prompt (or empty)
    assert len(messages) == 1
    assert messages[0]["role"] == "system"
    # Should not contain tool-related text
    assert "<tools>" not in messages[0]["content"]


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_custom_system_prompt_with_tools(model_name: str, renderer_name: str):
    """Test that custom system prompt is combined with tools."""
    tokenizer = get_tokenizer(model_name)
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    custom_prompt = "You are a helpful assistant."
    tools_toolspec: list[ToolSpec] = [
        {
            "name": "search",
            "description": "Search",
            "parameters": {"type": "object", "properties": {}},
        }
    ]

    tools_for_hf = _hf_tools_for_model(model_name, tools_toolspec)
    messages_list: list[Message] = [{"role": "user", "content": "Help me"}]

    # Tinker-cookbook approach
    convo = (
        renderer.create_conversation_prefix_with_tools(tools_toolspec, custom_prompt)
        + messages_list
    )
    cookbook_tokens = renderer.build_generation_prompt(convo).to_ints()

    # HuggingFace approach - need to manually add system message
    hf_messages = [{"role": "system", "content": custom_prompt}] + messages_list
    hf_tokens = hf_tokenizer.apply_chat_template(
        hf_messages,
        tools=tools_for_hf,
        tokenize=True,
        add_generation_prompt=True,
        **_hf_template_kwargs(renderer_name),
    )

    hf_tokens_list = extract_token_ids(hf_tokens)

    assert cookbook_tokens == hf_tokens_list, (
        f"Token mismatch with custom system prompt!\n"
        f"Cookbook: {tokenizer.decode(cookbook_tokens)}\n\n"
        f"HF: {hf_tokenizer.decode(hf_tokens_list)}"
    )


@pytest.mark.parametrize("model_name,renderer_name", ALL_QWEN_MODELS)
def test_qwen3_preserves_insertion_order(model_name: str, renderer_name: str):
    """Test that JSON keys preserve insertion order (not sorted)."""
    tokenizer = get_tokenizer(model_name)
    hf_tokenizer = AutoTokenizer.from_pretrained(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    # Tool with properties in specific order
    tools_toolspec: list[ToolSpec] = [
        {
            "name": "complex_tool",
            "description": "A complex tool",
            "parameters": {
                "type": "object",
                "properties": {
                    "zebra": {"type": "string"},
                    "apple": {"type": "string"},
                },
            },
        }
    ]

    tools_for_hf = _hf_tools_for_model(model_name, tools_toolspec)
    messages_list: list[Message] = [{"role": "user", "content": "Test"}]

    # Tinker-cookbook approach
    convo = renderer.create_conversation_prefix_with_tools(tools_toolspec, "") + messages_list
    cookbook_tokens = renderer.build_generation_prompt(convo).to_ints()

    # HuggingFace approach
    hf_tokens = hf_tokenizer.apply_chat_template(
        messages_list,
        tools=tools_for_hf,
        tokenize=True,
        add_generation_prompt=True,
        **_hf_template_kwargs(renderer_name),
    )

    # Should match exactly (HF doesn't sort, preserves insertion order)
    hf_tokens_list = extract_token_ids(hf_tokens)

    assert cookbook_tokens == hf_tokens_list, (
        f"Token mismatch - key ordering issue!\n"
        f"Cookbook: {tokenizer.decode(cookbook_tokens)}\n\n"
        f"HF: {hf_tokenizer.decode(hf_tokens_list)}"
    )
