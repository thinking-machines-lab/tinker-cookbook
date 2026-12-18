"""
Tests for tinker_cookbook renderers against HuggingFace chat templates.

These tests verify that tinker-cookbook renderers produce identical token sequences
to HuggingFace's chat templates. This is important because:

1. The OpenAI-compatible inference endpoint (/chat/completions) uses HuggingFace
   chat templates to render conversations to tokens.
2. Users who train with tinker-cookbook and want to use the OpenAI endpoint for
   inference need their training to use HF-compatible rendering.

For models with thinking capabilities (Qwen3, DeepSeek), we test both the default
renderer (thinking enabled) and the disable_thinking variant.

See docs/rendering.mdx for more details on the rendering system.
See docs/compatible-apis/openai.mdx for the OpenAI-compatible endpoint documentation.

Testing guidelines:
- Don't test things that are clearly verified by HF equivalence tests (build_generation_prompt,
  build_supervised_example with basic conversations). HF equivalence tests ensure correctness.
- DO test parse_response and parsing logic - HF doesn't do parsing, so we need those tests.
- Keep tests focused on tricky logic, not trivial operations.
"""

import copy
import json
import random
import uuid
from collections.abc import Callable
from typing import cast

import pytest
from PIL import Image

from tinker_cookbook.exceptions import RendererError
from tinker_cookbook.image_processing_utils import get_image_processor
from tinker_cookbook.model_info import get_model_attributes, get_recommended_renderer_name
from tinker_cookbook.renderers import (
    Message,
    TextPart,
    ThinkingPart,
    ToolCall,
    TrainOnWhat,
    get_registered_renderer_names,
    get_renderer,
    is_renderer_registered,
    register_renderer,
    unregister_renderer,
)
from tinker_cookbook.renderers.base import (
    ContentPart,
    ImagePart,
    Renderer,
    ensure_list,
    ensure_text,
    format_content_as_string,
    has_thinking,
)
from tinker_cookbook.renderers.deepseek_v3 import DeepSeekV3ThinkingRenderer
from tinker_cookbook.renderers.deepseek_v4_1 import DeepSeekV4_1Renderer
from tinker_cookbook.renderers.glm5_3 import Glm5_3Renderer
from tinker_cookbook.renderers.kimi_k2 import KimiK2Renderer
from tinker_cookbook.renderers.kimi_k25 import KimiK25Renderer
from tinker_cookbook.renderers.nemotron3 import Nemotron3Renderer
from tinker_cookbook.renderers.qwen3 import Qwen3Renderer
from tinker_cookbook.renderers.qwen3_5 import Qwen3_5Renderer
from tinker_cookbook.renderers.qwen3_8 import Qwen3_8Renderer
from tinker_cookbook.renderers.testing_utils import (
    extract_token_ids,
    skip_if_deepseek_tokenizer_bug,
)
from tinker_cookbook.tokenizer_utils import (
    get_registered_tokenizer_names,
    get_tokenizer,
    is_tokenizer_registered,
    register_tokenizer,
    unregister_tokenizer,
)

# =============================================================================
# Conversation Generator (seeded random conversations for parametrized tests)
# =============================================================================


def _rand_str(rng: random.Random, length: int = 8) -> str:
    return uuid.UUID(int=rng.getrandbits(128)).hex[:length]


def _rand_tool_call(rng: random.Random) -> ToolCall:
    return ToolCall(
        function=ToolCall.FunctionBody(
            name=f"tool_{_rand_str(rng, 6)}",
            arguments=json.dumps({"arg": _rand_str(rng)}),
        ),
        id=f"call_{_rand_str(rng)}",
    )


def generate_conversation(
    seed: int,
    *,
    include_system: bool = True,
    include_tool_calls: bool = True,
    include_thinking: bool = True,
    min_turns: int = 2,
    max_turns: int = 10,
    end_with_assistant: bool = True,
) -> list[Message]:
    rng = random.Random(seed)
    messages: list[Message] = []

    if include_system and rng.random() < 0.5:
        messages.append(Message(role="system", content=f"system_{_rand_str(rng)}"))

    num_turns = rng.randint(min_turns, max_turns)

    for turn in range(num_turns):
        is_last_turn = turn == num_turns - 1
        messages.append(Message(role="user", content=f"user_{_rand_str(rng)}"))

        if is_last_turn and not end_with_assistant:
            break

        has_thinking = include_thinking and rng.random() < 0.5
        has_tool_call = include_tool_calls and rng.random() < 0.3

        if has_thinking:
            content: str | list[ContentPart] = [
                ThinkingPart(type="thinking", thinking=f"think_{_rand_str(rng)}"),
                TextPart(type="text", text=f"asst_{_rand_str(rng)}"),
            ]
        else:
            content = f"asst_{_rand_str(rng)}"

        if has_tool_call:
            tool_call = _rand_tool_call(rng)
            messages.append(Message(role="assistant", content=content, tool_calls=[tool_call]))
            assert tool_call.id is not None
            messages.append(
                Message(
                    role="tool",
                    content=json.dumps({"result": _rand_str(rng)}),
                    tool_call_id=tool_call.id,
                    name=tool_call.function.name,
                )
            )
            messages.append(Message(role="assistant", content=f"followup_{_rand_str(rng)}"))
        else:
            messages.append(Message(role="assistant", content=content))

    return messages


# =============================================================================
# Test Conversation Definitions
# =============================================================================
# These functions provide reusable conversations for testing different scenarios.
# Each returns a list of Message dicts that can be used across multiple tests.


def get_basic_3turn_conversation() -> list[Message]:
    """Simple 3-turn conversation: user -> assistant -> user.

    This is the standard test case for generation prompt testing.
    """
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm fine, thank you!"},
        {"role": "user", "content": "What is the capital of France?"},
    ]


def get_basic_2turn_conversation() -> list[Message]:
    """Simple 2-turn conversation: user -> assistant.

    This is the standard test case for supervised example testing.
    """
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm fine, thank you!"},
    ]


def get_system_message_3turn_conversation() -> list[Message]:
    """3-turn conversation with a nontrivial system message.

    Tests that renderers correctly handle system messages with real instructions.
    """
    return [
        {
            "role": "system",
            "content": "You are a helpful coding assistant. Always explain your reasoning step by step.",
        },
        {"role": "user", "content": "How do I reverse a string in Python?"},
        {"role": "assistant", "content": "You can use slicing: `s[::-1]` to reverse a string."},
        {"role": "user", "content": "Can you show me another way?"},
    ]


def get_system_message_2turn_conversation() -> list[Message]:
    """2-turn conversation with a nontrivial system message.

    Tests that renderers correctly handle system messages with real instructions.
    """
    return [
        {
            "role": "system",
            "content": "You are a helpful coding assistant. Always explain your reasoning step by step.",
        },
        {"role": "user", "content": "How do I reverse a string in Python?"},
        {"role": "assistant", "content": "You can use slicing: `s[::-1]` to reverse a string."},
    ]


def get_basic_4turn_conversation() -> list[Message]:
    """Simple 4-turn conversation: user -> assistant -> user -> assistant.

    This is the standard test case for multi-turn supervised example testing.
    """
    return [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "The answer is 4."},
        {"role": "user", "content": "And what is 3+3?"},
        {"role": "assistant", "content": "The answer is 6."},
    ]


def get_tool_call_conversation() -> list[Message]:
    """Full tool use conversation with tool call and response.

    Includes: user request -> assistant tool call -> tool response -> assistant final answer.
    Ends with assistant (for supervised tests).
    """
    return [
        {"role": "user", "content": "What's the weather in San Francisco?"},
        {
            "role": "assistant",
            "content": "I'll check the weather for you.",
            "tool_calls": [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather",
                        arguments='{"location": "San Francisco"}',
                    ),
                    id="call_123",
                )
            ],
        },
        {
            "role": "tool",
            "content": '{"temperature": 72, "condition": "sunny"}',
            "tool_call_id": "call_123",
            "name": "get_weather",  # Required by GptOss, optional for others
        },
        {"role": "assistant", "content": "The weather in San Francisco is sunny with 72°F."},
    ]


def get_tool_call_gen_conversation() -> list[Message]:
    """Tool use conversation for generation testing (ends with tool response).

    Tests generating assistant response after receiving tool output.
    """
    return get_tool_call_conversation()[:-1]


def get_parallel_tool_call_conversation() -> list[Message]:
    """Tool use with two parallel calls, so two tool responses follow each other.

    Ends with assistant (for supervised tests).
    """
    return [
        {"role": "user", "content": "What's the weather in Paris and in Rome?"},
        {
            "role": "assistant",
            "content": "I'll check both cities.",
            "tool_calls": [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather", arguments='{"location": "Paris"}'
                    ),
                    id="call_1",
                ),
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather", arguments='{"location": "Rome"}'
                    ),
                    id="call_2",
                ),
            ],
        },
        {
            "role": "tool",
            "content": '{"temperature": 20, "condition": "cloudy"}',
            "tool_call_id": "call_1",
            "name": "get_weather",
        },
        {
            "role": "tool",
            "content": '{"temperature": 25, "condition": "sunny"}',
            "tool_call_id": "call_2",
            "name": "get_weather",
        },
        {"role": "assistant", "content": "Paris is cloudy at 20 and Rome is sunny at 25."},
    ]


def get_parallel_tool_call_gen_conversation() -> list[Message]:
    """Parallel tool calls for generation testing (ends with the second tool response)."""
    return get_parallel_tool_call_conversation()[:-1]


def get_4turn_thinking_conversation() -> list[Message]:
    """4-turn conversation with ThinkingPart in assistant messages.

    Tests thinking content handling in multi-turn conversations.
    """
    return [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="First turn reasoning here."),
                TextPart(type="text", text="The answer is 4."),
            ],
        },
        {"role": "user", "content": "And what is 3+3?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="Second turn reasoning here."),
                TextPart(type="text", text="The answer is 6."),
            ],
        },
    ]


def get_thinking_with_whitespace_conversation() -> list[Message]:
    """Conversation with leading whitespace in ThinkingPart and TextPart."""
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="\nLet me respond politely.\n"),
                TextPart(type="text", text="\n\nI'm fine, thank you!"),
            ],
        },
    ]


def get_multiturn_thinking_conversation() -> list[Message]:
    """Multi-turn conversation with thinking in assistant messages.

    Used for testing extension property with thinking content.
    """
    return [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="Let me add 2+2."),
                TextPart(type="text", text="The answer is 4."),
            ],
        },
        {"role": "user", "content": "What is 3+3?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="Let me add 3+3."),
                TextPart(type="text", text="The answer is 6."),
            ],
        },
    ]


def get_multiturn_tool_conversation() -> list[Message]:
    """Multi-turn conversation with tool calls.

    Used for testing extension property with tool calling.
    """
    return [
        {"role": "user", "content": "What's the weather in NYC?"},
        {
            "role": "assistant",
            "content": "Let me check the weather for you.",
            "tool_calls": [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather",
                        arguments='{"location": "NYC"}',
                    ),
                    id="call_1",
                )
            ],
        },
        {
            "role": "tool",
            "content": '{"temperature": 72, "condition": "sunny"}',
            "tool_call_id": "call_1",
            "name": "get_weather",
        },
        {"role": "assistant", "content": "The weather in NYC is sunny with 72°F."},
        {"role": "user", "content": "What about San Francisco?"},
        {
            "role": "assistant",
            "content": "Let me check SF weather.",
            "tool_calls": [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather",
                        arguments='{"location": "San Francisco"}',
                    ),
                    id="call_2",
                )
            ],
        },
        {
            "role": "tool",
            "content": '{"temperature": 65, "condition": "foggy"}',
            "tool_call_id": "call_2",
            "name": "get_weather",
        },
        {"role": "assistant", "content": "San Francisco is foggy at 65°F."},
    ]


def get_multiturn_thinking_and_tool_conversation() -> list[Message]:
    """Multi-turn conversation with both thinking AND tool calls.

    Tests complex interactions with both thinking blocks and tool calling.
    """
    return [
        {"role": "user", "content": "What's the weather in NYC?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="I need to check the weather API."),
                TextPart(type="text", text="Let me look that up."),
            ],
            "tool_calls": [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name="get_weather",
                        arguments='{"location": "NYC"}',
                    ),
                    id="call_1",
                )
            ],
        },
        {
            "role": "tool",
            "content": '{"temperature": 72}',
            "tool_call_id": "call_1",
            "name": "get_weather",
        },
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="The API returned 72 degrees."),
                TextPart(type="text", text="NYC is 72°F."),
            ],
        },
        {"role": "user", "content": "Is that warm?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="72°F is about 22°C, which is pleasant."),
                TextPart(type="text", text="Yes, 72°F is comfortable room temperature."),
            ],
        },
    ]


# Conversation registry for parametrized tests
# Maps conversation ID to (factory_function, description, requires_tools)
CONVERSATION_REGISTRY: dict[str, tuple[Callable[[], list[Message]], str, bool]] = {
    "basic_3turn": (get_basic_3turn_conversation, "basic 3-turn conversation", False),
    "basic_2turn": (get_basic_2turn_conversation, "basic 2-turn conversation", False),
    "system_3turn": (get_system_message_3turn_conversation, "3-turn with system message", False),
    "system_2turn": (get_system_message_2turn_conversation, "2-turn with system message", False),
    "tool_call": (get_tool_call_conversation, "tool call conversation (supervised)", True),
    "tool_call_gen": (get_tool_call_gen_conversation, "tool call conversation (generation)", True),
    "parallel_tool_call": (
        get_parallel_tool_call_conversation,
        "parallel tool call conversation (supervised)",
        True,
    ),
    "parallel_tool_call_gen": (
        get_parallel_tool_call_gen_conversation,
        "parallel tool call conversation (generation)",
        True,
    ),
    "thinking_4turn": (get_4turn_thinking_conversation, "4-turn with thinking", False),
    "thinking_and_tool": (
        get_multiturn_thinking_and_tool_conversation,
        "multi-turn with thinking and tools",
        True,
    ),
    # Random conversations ending with user (for generation tests) - with tools/thinking
    **{
        f"random_gen_{seed}": (
            lambda s=seed: generate_conversation(s, end_with_assistant=False),
            f"random gen conversation (seed={seed})",
            True,  # May contain tools
        )
        for seed in [1, 42, 123, 456, 999]
    },
    # Random conversations ending with assistant (for supervised tests) - with tools/thinking
    **{
        f"random_sup_{seed}": (
            lambda s=seed: generate_conversation(s, end_with_assistant=True),
            f"random sup conversation (seed={seed})",
            True,  # May contain tools
        )
        for seed in [1, 42, 123, 456, 999]
    },
}


# Models that support tool calling in their renderers
TOOL_CAPABLE_MODELS = {
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "moonshotai/Kimi-K2-Thinking",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "openai/gpt-oss-20b",
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.3-Flash",
}


# =============================================================================
# HF Compatibility Tests (parametrized by model and conversation)
# =============================================================================


# Models for HF generation/supervised tests
# Format: (model_name, renderer_override, hf_kwargs)
# - model_name: HuggingFace model ID
# - renderer_override: None to use get_recommended_renderer_name, or a specific renderer name
# - hf_kwargs: Extra kwargs to pass to apply_chat_template (e.g., {"thinking": True})
_HF_TEST_MODELS = [
    ("meta-llama/Llama-3.1-8B-Instruct", None, {}),
    ("Qwen/Qwen3-8B", None, {}),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", None, {}),
    ("deepseek-ai/DeepSeek-V3.1", None, {}),  # non-thinking (default)
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3_thinking", {"thinking": True}),  # thinking mode
    ("deepseek-ai/DeepSeek-V4.1-Flash", None, {}),  # thinking, reasoning effort high (HF default)
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_low_reasoning", {"reasoning_effort": "low"}),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_max_reasoning", {"reasoning_effort": "max"}),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_disable_thinking", {"thinking_mode": "chat"}),
    ("openai/gpt-oss-20b", None, {}),
    ("moonshotai/Kimi-K2-Thinking", None, {}),
    ("Qwen/Qwen3-VL-30B-A3B-Instruct", None, {}),
    ("Qwen/Qwen3.6-35B-A3B", None, {}),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking", {"enable_thinking": False}),
    ("Qwen/Qwen3.8-27B", None, {}),  # default renderer qwen3_8 = reasoning effort xhigh
    ("Qwen/Qwen3.8-27B", "qwen3_8_medium_reasoning", {"reasoning_effort": "medium"}),
    ("Qwen/Qwen3.8-27B", "qwen3_8_low_reasoning", {"reasoning_effort": "low"}),
    ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking", {"enable_thinking": False}),
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "nemotron3_ultra_disable_thinking",
        {"enable_thinking": False},
    ),
    ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nemotron3_ultra_disable_thinking",
        {"enable_thinking": False},
    ),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nemotron3_ultra_medium_thinking",
        {"medium_effort": True},
    ),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nemotron3_disable_thinking",
        {"enable_thinking": False},
    ),
    ("zai-org/GLM-5.3", None, {}),
    ("zai-org/GLM-5.3", "glm5_3_low_reasoning", {"reasoning_effort": "low"}),
    ("zai-org/GLM-5.3-Flash", None, {}),
    ("zai-org/GLM-5.3-Flash", "glm5_3_low_reasoning", {"reasoning_effort": "low"}),
]

# Models whose tool call format matches HF's apply_chat_template exactly.
# Excluded models with intentional differences:
# - Llama3: see llama3.py docstring (double-encoding, assistant content handling)
# - gpt-oss: no HF template
_HF_TOOL_COMPATIBLE_MODELS = {
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "moonshotai/Kimi-K2-Thinking",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.3-Flash",
}

# Conversations for generation tests (end with user message or tool response)
# Note: Random conversations are tested in consistency tests, not HF comparison,
# because they can have complex thinking+tool combinations with HF format quirks.
_GENERATION_CONVERSATIONS = [
    "basic_3turn",
    "system_3turn",
    "tool_call_gen",
    "parallel_tool_call_gen",
]


def _conversation_has_tools(messages: list[Message]) -> bool:
    """Check if a conversation contains tool calls or tool responses."""
    return any("tool_calls" in m or m["role"] == "tool" for m in messages)


def _add_llama3_date_prefix(messages: list[Message]) -> list[Message]:
    """Add date prefix to messages for Llama models."""
    # Use the hardcoded date from the mirrored tokenizer's chat template
    date_prefix = "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
    messages = copy.deepcopy(messages)
    if messages and messages[0]["role"] == "system":
        assert isinstance(messages[0]["content"], str)
        messages[0]["content"] = date_prefix + messages[0]["content"]
    else:
        messages = [Message(role="system", content=date_prefix)] + messages
    return messages


@pytest.mark.parametrize("conv_id", _GENERATION_CONVERSATIONS)
@pytest.mark.parametrize("model_name,renderer_override,hf_kwargs", _HF_TEST_MODELS)
def test_generation_against_hf_chat_templates(
    model_name: str, renderer_override: str | None, hf_kwargs: dict, conv_id: str
):
    """Test generation prompt against HF chat templates.

    Parametrized by model and conversation type. Tests that our renderer produces
    identical tokens to HuggingFace's chat template for the same conversation.
    """
    conv_factory, conv_desc, requires_tools = CONVERSATION_REGISTRY[conv_id]
    convo = conv_factory()

    # Skip tool-containing conversations for models with intentional HF differences
    if _conversation_has_tools(convo) and model_name not in _HF_TOOL_COMPATIBLE_MODELS:
        pytest.skip(
            f"{model_name} has intentional tool format differences from HF (see renderer docstring)"
        )

    tokenizer = get_tokenizer(model_name)
    attributes = get_model_attributes(model_name)
    image_processor = get_image_processor(model_name) if attributes.is_vl else None

    # Use renderer_override if provided, otherwise use default logic
    if renderer_override is not None:
        render_name = renderer_override
    elif model_name.startswith("openai"):
        render_name = "gpt_oss_medium_reasoning"
    else:
        render_name = get_recommended_renderer_name(model_name)
    cookbook_renderer = get_renderer(render_name, tokenizer, image_processor)

    modified_cookbook_convo = (
        _add_llama3_date_prefix(convo) if model_name.startswith("meta") else convo
    )
    # ^^^ modify the cookbook convo just for llama3, where we chose not to match the HF template

    # Extract tools from tool_declare messages and filter them out when converting to OpenAI format
    tools_for_hf = None
    hf_convo = []
    for m in convo:
        if m["role"] == "tool_declare":
            # Parse the JSON content to extract tools for HF
            tools_for_hf = json.loads(ensure_text(m["content"]))
        else:
            openai_msg = cookbook_renderer.to_openai_message(m)
            hf_convo.append(openai_msg)

    cookbook_tokens = cookbook_renderer.build_generation_prompt(modified_cookbook_convo).to_ints()
    hf_tokens = tokenizer.apply_chat_template(
        hf_convo, tools=tools_for_hf, add_generation_prompt=True, tokenize=True, **hf_kwargs
    )

    hf_tokens_list = extract_token_ids(hf_tokens)

    assert cookbook_tokens == hf_tokens_list, (
        f"[{conv_desc}] Cookbook tokens: {cookbook_tokens}\n"
        f"Cookbook string: {tokenizer.decode(cookbook_tokens)}\n"
        f"HF tokens: {hf_tokens_list}\n"
        f"HF string: {tokenizer.decode(hf_tokens_list)}"
    )


# Models for supervised tests
# Excluded:
# - gpt-oss: analysis channel diverges from HF template
# - Qwen/Qwen3-8B: HF template adds empty <think> blocks to non-thinking messages
# - zai-org/GLM-5.3: supervised examples intentionally end with the turn terminator
#   (<|user|>/<|observation|>), which the HF template does not emit; supervised HF
#   comparisons live in glm5_3_test.py with explicit terminator handling
# Format: (model_name, renderer_override, hf_kwargs) - same as _HF_TEST_MODELS
_SUPERVISED_TEST_MODELS = [
    ("meta-llama/Llama-3.1-8B-Instruct", None, {}),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", None, {}),
    ("deepseek-ai/DeepSeek-V3.1", None, {}),  # non-thinking (default)
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3_thinking", {"thinking": True}),  # thinking mode
    ("deepseek-ai/DeepSeek-V4.1-Flash", None, {}),  # thinking, reasoning effort high (HF default)
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_low_reasoning", {"reasoning_effort": "low"}),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_max_reasoning", {"reasoning_effort": "max"}),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_disable_thinking", {"thinking_mode": "chat"}),
    ("moonshotai/Kimi-K2-Thinking", None, {}),
    ("Qwen/Qwen3-VL-30B-A3B-Instruct", None, {}),
    ("Qwen/Qwen3.6-35B-A3B", None, {}),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking", {"enable_thinking": False}),
    ("Qwen/Qwen3.8-27B", None, {}),  # default renderer qwen3_8 = reasoning effort xhigh
    ("Qwen/Qwen3.8-27B", "qwen3_8_medium_reasoning", {"reasoning_effort": "medium"}),
    ("Qwen/Qwen3.8-27B", "qwen3_8_low_reasoning", {"reasoning_effort": "low"}),
    ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking", {"enable_thinking": False}),
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "nemotron3_ultra_disable_thinking",
        {"enable_thinking": False},
    ),
    ("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nemotron3_ultra_disable_thinking",
        {"enable_thinking": False},
    ),
    (
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nemotron3_ultra_medium_thinking",
        {"medium_effort": True},
    ),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", None, {}),
    (
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "nemotron3_disable_thinking",
        {"enable_thinking": False},
    ),
]

# Conversations for supervised tests (end with assistant message)
# Note: Random conversations are tested in consistency tests, not HF comparison.
_SUPERVISED_CONVERSATIONS = [
    "basic_2turn",
    "system_2turn",
    "tool_call",
    "parallel_tool_call",
]


@pytest.mark.parametrize("conv_id", _SUPERVISED_CONVERSATIONS)
@pytest.mark.parametrize("model_name,renderer_override,hf_kwargs", _SUPERVISED_TEST_MODELS)
def test_supervised_example_against_hf_chat_templates(
    model_name: str, renderer_override: str | None, hf_kwargs: dict, conv_id: str
):
    """Test supervised example against HF chat templates.

    Parametrized by model and conversation type. Tests that our renderer produces
    identical tokens to HuggingFace's chat template for the same conversation.
    """
    conv_factory, conv_desc, requires_tools = CONVERSATION_REGISTRY[conv_id]
    convo = conv_factory()

    # Skip tool-containing conversations for models with intentional HF differences
    if _conversation_has_tools(convo) and model_name not in _HF_TOOL_COMPATIBLE_MODELS:
        pytest.skip(
            f"{model_name} has intentional tool format differences from HF (see renderer docstring)"
        )

    # Skip supervised tests for thinking renderer - we intentionally don't add </think> to the
    # last message (supervised target) so it can preserve ThinkingPart, unlike HF which always
    # adds it. A target without a ThinkingPart has nothing to preserve and stays HF-compatible.
    if renderer_override in _RENDERERS_THAT_DIVERGE_FROM_HF_FOR_THE_TARGET:
        pytest.skip(f"{renderer_override} renders the supervised target the way sampling makes it")

    tokenizer = get_tokenizer(model_name)
    attributes = get_model_attributes(model_name)
    image_processor = get_image_processor(model_name) if attributes.is_vl else None

    # Use renderer_override if provided, otherwise use default logic
    if renderer_override is not None:
        render_name = renderer_override
    elif model_name.startswith("openai"):
        render_name = "gpt_oss_medium_reasoning"
    else:
        render_name = get_recommended_renderer_name(model_name)
    cookbook_renderer = get_renderer(render_name, tokenizer, image_processor)

    modified_cookbook_convo = (
        _add_llama3_date_prefix(convo) if model_name.startswith("meta") else convo
    )
    # ^^^ modify the cookbook convo just for llama3, where we chose not to match the HF template

    # Extract tools from tool_declare messages and filter them out when converting to OpenAI format
    tools_for_hf = None
    hf_convo = []
    for m in convo:
        if m["role"] == "tool_declare":
            # Parse the JSON content to extract tools for HF
            tools_for_hf = json.loads(ensure_text(m["content"]))
        else:
            openai_msg = cookbook_renderer.to_openai_message(m)
            hf_convo.append(openai_msg)

    cookbook_model_input, _ = cookbook_renderer.build_supervised_example(modified_cookbook_convo)
    cookbook_tokens = cookbook_model_input.to_ints()
    hf_output = tokenizer.apply_chat_template(
        hf_convo, tools=tools_for_hf, tokenize=False, add_generation_prompt=False, **hf_kwargs
    )
    assert isinstance(hf_output, str)
    # The text, not the tokens. `apply_chat_template` tokenizes a whole conversation at once
    # and an example is a prompt plus what was sampled after it, so the two segment the same
    # string differently wherever a boundary falls inside a merge: `<think>\n` is
    # `<think>`,`\n` in a prompt that stops between them and `<think>`,`\n\n` in a document
    # that does not. Both decode the same, and only one is reachable by sampling.
    rendered = tokenizer.decode(cookbook_tokens)
    # Templates differ on whether the last turn ends with the turn separator; ours writes it
    # before the *next* turn, so a whole-conversation render never carries a trailing one.
    # `removesuffix` takes exactly that one and is a no-op where the template wrote none.
    expected = hf_output.removesuffix("\n")

    assert rendered == expected, f"[{conv_desc}]\nrendered: {rendered!r}\nexpected: {expected!r}"


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen/Qwen3-8B",
    ],
)
def test_tokenization_boundary_with_whitespace(model_name: str):
    """Test that whitespace in ThinkingPart/TextPart tokenizes correctly vs HF.

    Qwen3 is excluded from supervised HF tests (empty <think> blocks), so we
    test the whitespace case separately here.
    """
    convo = get_thinking_with_whitespace_conversation()

    tokenizer = get_tokenizer(model_name)
    attributes = get_model_attributes(model_name)
    image_processor = get_image_processor(model_name) if attributes.is_vl else None
    render_name = get_recommended_renderer_name(model_name)
    cookbook_renderer = get_renderer(render_name, tokenizer, image_processor)

    hf_convo = [cookbook_renderer.to_openai_message(m) for m in convo]

    cookbook_model_input, _ = cookbook_renderer.build_supervised_example(convo)
    cookbook_tokens = cookbook_model_input.to_ints()
    hf_output = tokenizer.apply_chat_template(hf_convo, tokenize=False, add_generation_prompt=False)
    assert isinstance(hf_output, str)
    hf_tokens = tokenizer.encode(hf_output.rstrip("\n"), add_special_tokens=False)

    # Verify decoded strings match (this should pass)
    cookbook_decoded = tokenizer.decode(cookbook_tokens)
    hf_decoded = tokenizer.decode(hf_tokens)
    assert cookbook_decoded == hf_decoded, "Decoded strings should match even if tokens differ"

    # Verify tokens match
    assert cookbook_tokens == hf_tokens, (
        f"Token mismatch with whitespace content.\n"
        f"Cookbook tokens: {cookbook_tokens}\n"
        f"HF tokens: {hf_tokens}\n"
        f"Both decode to: {cookbook_decoded!r}"
    )


# =============================================================================
# Tool Use Rendering Tests
# =============================================================================


@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3.6-35B-A3B",
        "Qwen/Qwen3.8-27B",
        # Llama3 does not support tool calling - see llama3.py docstring
        "deepseek-ai/DeepSeek-V3.1",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "moonshotai/Kimi-K2-Thinking",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        "openai/gpt-oss-20b",
    ],
)
def test_tool_call_supervised_rendering(model_name: str):
    """Test that tool call conversations render without errors.

    Verifies that our renderers handle tool call conversations correctly
    for supervised learning.
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    convo = get_tool_call_conversation()

    tokenizer = get_tokenizer(model_name)
    attributes = get_model_attributes(model_name)
    image_processor = get_image_processor(model_name) if attributes.is_vl else None
    render_name = (
        get_recommended_renderer_name(model_name)
        if not model_name.startswith("openai")
        else "gpt_oss_medium_reasoning"
    )
    cookbook_renderer = get_renderer(render_name, tokenizer, image_processor)

    # Build supervised example - should not raise
    model_input, weights = cookbook_renderer.build_supervised_example(convo)
    tokens = model_input.to_ints()
    decoded = tokenizer.decode(tokens)

    # Verify basic structure
    assert len(tokens) > 0, "Should produce non-empty token sequence"
    assert len(weights) == len(tokens), "Weights should match token count"

    # Verify tool-related content appears in output
    # Different renderers format tool calls differently:
    # - Qwen3: <tool_call>{"name": "get_weather", ...}</tool_call>
    # - Llama3: <function=get_weather>...</function>
    # - DeepSeek: <｜tool▁sep｜>get_weather
    # - Kimi K2: Uses tool_id (functions.name:idx or just the id) + arguments
    # - GptOss: to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{args}
    # Check for tool arguments which all formats include
    assert "San Francisco" in decoded, f"Tool argument should appear in rendered output: {decoded}"

    # Check for either the function name or the tool_call_id
    has_tool_indicator = "get_weather" in decoded or "call_123" in decoded
    assert has_tool_indicator, f"Tool name or ID should appear in rendered output: {decoded}"


# =============================================================================
# Thinking Stripping Tests (multi-turn with thinking content)
# =============================================================================


@pytest.mark.parametrize(
    "model_name,renderer_class",
    [
        ("Qwen/Qwen3-8B", Qwen3Renderer),
        ("Qwen/Qwen3.6-35B-A3B", Qwen3_5Renderer),
        ("deepseek-ai/DeepSeek-V3.1", DeepSeekV3ThinkingRenderer),
        ("deepseek-ai/DeepSeek-V4.1-Flash", DeepSeekV4_1Renderer),
        ("moonshotai/Kimi-K2-Thinking", KimiK2Renderer),
        ("moonshotai/Kimi-K2.5", KimiK25Renderer),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", Nemotron3Renderer),
        # GLM-5.3 is absent: its default preserves thinking (HF clear_thinking=False
        # default); stripping is covered in glm5_3_test.py with an explicit True.
    ],
)
def test_strip_thinking_from_history_default(model_name: str, renderer_class):
    """
    Test that renderers with strip_thinking_from_history=True (default) only preserve
    the last assistant message's thinking. Earlier assistant thinking blocks are stripped.
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = renderer_class(tokenizer)  # Default strip_thinking_from_history=True

    messages = get_4turn_thinking_conversation()
    model_input, _ = renderer.build_supervised_example(messages)
    decoded = tokenizer.decode(model_input.to_ints())

    # First assistant message should have thinking stripped
    assert "First turn reasoning" not in decoded, (
        f"First turn thinking should be stripped:\n{decoded}"
    )
    # Second (last) assistant message should preserve thinking
    assert "Second turn reasoning" in decoded, f"Last turn thinking should be preserved:\n{decoded}"


@pytest.mark.parametrize(
    "model_name,renderer_class",
    [
        ("Qwen/Qwen3-8B", Qwen3Renderer),
        ("Qwen/Qwen3.6-35B-A3B", Qwen3_5Renderer),
        # Qwen3.8 defaults to strip_thinking_from_history=False already; this
        # confirms the explicit kwarg keeps working.
        ("Qwen/Qwen3.8-27B", Qwen3_8Renderer),
        ("deepseek-ai/DeepSeek-V3.1", DeepSeekV3ThinkingRenderer),
        ("deepseek-ai/DeepSeek-V4.1-Flash", DeepSeekV4_1Renderer),
        ("moonshotai/Kimi-K2-Thinking", KimiK2Renderer),
        ("moonshotai/Kimi-K2.5", KimiK25Renderer),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", Nemotron3Renderer),
        ("zai-org/GLM-5.3", Glm5_3Renderer),
    ],
)
def test_strip_thinking_from_history_false(model_name: str, renderer_class):
    """
    Test that strip_thinking_from_history=False preserves thinking in ALL messages.
    This mode is used for multi-turn RL where the extension property is needed.
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = renderer_class(tokenizer, strip_thinking_from_history=False)

    messages = get_4turn_thinking_conversation()
    model_input, _ = renderer.build_supervised_example(messages)
    decoded = tokenizer.decode(model_input.to_ints())

    # Both thinking blocks should be present
    assert "First turn reasoning" in decoded, (
        f"First thinking should be preserved with strip_thinking_from_history=False: {decoded}"
    )
    assert "Second turn reasoning" in decoded, f"Second thinking should be preserved: {decoded}"


# =============================================================================
# Supervised/Generation/Parse Consistency Tests
# =============================================================================


def _split_by_weights(tokens: list[int], weights: list[float]) -> tuple[list[int], list[int]]:
    """Split token sequence into observation (weight=0) and action (weight=1) parts.

    Assumes weights are like 000...0111...1 (zeros then ones).
    Returns (ob, ac) where ob has all weight=0 tokens and ac has all weight=1 tokens.
    """
    assert len(tokens) == len(weights), (
        f"Token/weight length mismatch: {len(tokens)} vs {len(weights)}"
    )

    # Find the first non-zero weight
    first_nonzero = None
    for i, w in enumerate(weights):
        if w > 0:
            first_nonzero = i
            break

    if first_nonzero is None:
        # All zeros - no action tokens
        return tokens, []

    # Verify the pattern: all zeros before first_nonzero, all ones after
    for i, w in enumerate(weights):
        if i < first_nonzero:
            assert w == 0, f"Expected weight=0 at index {i}, got {w}"
        else:
            assert w == 1, f"Expected weight=1 at index {i}, got {w}"

    ob = tokens[:first_nonzero]
    ac = tokens[first_nonzero:]
    return ob, ac


def get_2turn_with_thinking() -> list[Message]:
    """2-turn conversation with thinking content in assistant message."""
    return [
        {"role": "user", "content": "Hello, how are you?"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="Let me respond politely."),
                TextPart(type="text", text="I'm fine, thank you!"),
            ],
        },
    ]


# Renderers for the consistency test - (model_name, renderer_name)
_CONSISTENCY_RENDERERS = [
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3"),
    ("meta-llama/Llama-3.1-8B-Instruct", "role_colon"),
    ("Qwen/Qwen3-8B", "qwen3"),
    ("Qwen/Qwen3-8B", "qwen3_disable_thinking"),
    ("Qwen/Qwen3-8B", "qwen3_instruct"),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5"),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_xhigh_reasoning"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking"),
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3"),
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3_thinking"),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1"),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_disable_thinking"),
    ("openai/gpt-oss-20b", "gpt_oss_medium_reasoning"),
    ("moonshotai/Kimi-K2-Thinking", "kimi_k2"),
    ("moonshotai/Kimi-K2.5", "kimi_k25"),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron3"),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron3_disable_thinking"),
    ("zai-org/GLM-5.3", "glm5_3_max_reasoning"),
    ("zai-org/GLM-5.3", "glm5_3_low_reasoning"),
]

# Conversations for the consistency test
_CONSISTENCY_CONVERSATIONS = [
    get_basic_2turn_conversation,
    get_2turn_with_thinking,
    get_tool_call_conversation,
    # Random conversations with tools/thinking
    lambda: generate_conversation(1, end_with_assistant=True),
    lambda: generate_conversation(42, end_with_assistant=True),
    lambda: generate_conversation(999, end_with_assistant=True),
]


# Renderers that don't support ThinkingPart content (use ensure_text)
_RENDERERS_WITHOUT_THINKING_SUPPORT = {"llama3", "role_colon"}

# Renderers that don't support tool calling
_RENDERERS_WITHOUT_TOOL_SUPPORT = {"role_colon"}

# These renderers cannot be given a turn that reasoned, so the conversation must have no
# ThinkingPart. `deepseekv3` and `kimi_k2` drop the reasoning; the other three raise, per
# `test_a_reasoning_off_renderer_refuses_a_turn_that_reasoned`.
_RENDERERS_WITH_THINKING_STRIPPING = {
    "qwen3_disable_thinking",
    "qwen3_5_disable_thinking",
    "qwen3_8_disable_thinking",
    "nemotron3_disable_thinking",
    "deepseekv3",
    "deepseekv4_1_disable_thinking",
    "kimi_k2",
}

# One renderer per class that sets `disables_thinking`. kimi_k25's covers
# `kimi_k26_disable_thinking` and nemotron3's covers `nemotron3_ultra_disable_thinking`, which
# subclass them.
_REASONING_OFF_RENDERERS = [
    ("Qwen/Qwen3-8B", "qwen3_disable_thinking"),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking"),
    ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking"),
    ("moonshotai/Kimi-K2.5", "kimi_k25_disable_thinking"),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron3_disable_thinking"),
]


@pytest.mark.parametrize("model_name,renderer_name", _REASONING_OFF_RENDERERS)
def test_a_reasoning_off_renderer_refuses_a_turn_that_reasoned(model_name: str, renderer_name: str):
    """These renderers tell the model not to reason, so a turn that reasoned cannot be trained.

    Without the reasoning the same turn renders fine, and its observation equals the prompt.
    """
    renderer = get_renderer(renderer_name, get_tokenizer(model_name))
    reasoned = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="r"),
                TextPart(type="text", text="a"),
            ],
        },
    ]

    with pytest.raises(RendererError, match="closes the think block"):
        renderer.build_supervised_example(cast(list[Message], reasoned))

    plain = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    model_input, weights = renderer.build_supervised_example(cast(list[Message], plain))
    observation = model_input.to_ints()[: [w > 0 for w in weights.tolist()].index(True)]
    assert (
        observation == renderer.build_generation_prompt(cast(list[Message], plain[:-1])).to_ints()
    )


@pytest.mark.parametrize(
    "model_name,renderer_name",
    sorted(set(_CONSISTENCY_RENDERERS) | set(_REASONING_OFF_RENDERERS)),
)
def test_a_turn_that_reasoned_is_never_trained_after_a_prompt_it_cannot_follow(
    model_name: str, renderer_name: str
):
    """A turn that reasoned is refused, or it is trained after the prompt it is sampled from.

    Refusing, rendering and dropping the reasoning are all fine. Training an example that does
    not start with its own generation prompt is not, because the model is never given that
    sequence.

    Catches a reasoning-off renderer added without `disables_thinking`: it would render the
    reasoning, and nothing else here would notice.
    """
    renderer = get_renderer(renderer_name, get_tokenizer(model_name))
    reasoned = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": [
                ThinkingPart(type="thinking", thinking="r"),
                TextPart(type="text", text="a"),
            ],
        },
    ]

    try:
        model_input, _ = renderer.build_supervised_example(cast(list[Message], reasoned))
    except RendererError:
        return  # declining to render it is one of the acceptable answers

    prompt = renderer.build_generation_prompt(cast(list[Message], reasoned[:-1])).to_ints()
    assert model_input.to_ints()[: len(prompt)] == prompt, (
        f"{renderer_name} trains a turn that reasoned after a prompt it cannot follow. If this "
        "renderer tells the model not to reason, set disables_thinking = True on it."
    )


# Renderers whose supervised target is rendered the way sampling produces it rather than the
# way the template renders history. HF writes a finished turn as history -- deepseek as a bare
# `</think>`, the opening tag living only in the generation prompt -- and no sampling can
# produce that, so the document comparison does not apply to the target.
_RENDERERS_THAT_DIVERGE_FROM_HF_FOR_THE_TARGET = {"deepseekv3_thinking"}

# Renderers whose supervised target keeps a header the generation prompt does not end with, so
# observation != generation_prompt however the boundary moves.
_RENDERERS_WITH_DIFFERENT_SUPERVISED_GEN_HEADERS = {"nemotron3"}


@pytest.mark.parametrize("conversation_fn", _CONSISTENCY_CONVERSATIONS)
@pytest.mark.parametrize("model_name,renderer_name", _CONSISTENCY_RENDERERS)
def test_every_example_of_a_split_conversation_starts_where_it_was_sampled(
    model_name: str, renderer_name: str, conversation_fn
):
    """A renderer without the extension property gets one example per trained message.

    Such a renderer writes an assistant message one way as history and another as the turn
    being produced, so a single sequence cannot show every turn the context it was sampled
    from -- which is what `build_supervised_examples` is for. It used to raise for every
    renderer but two, leaving callers with a multi-message turn no correct option at all.
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)
    if renderer.has_extension_property:
        pytest.skip(f"{renderer_name} extends, so one example already shows every turn")
    if type(renderer).build_supervised_examples is not Renderer.build_supervised_examples:
        pytest.skip(f"{renderer_name} splits its own way; this covers the default split")

    messages = conversation_fn()
    has_thinking_content = any(has_thinking(m["content"]) for m in messages)
    if has_thinking_content and renderer_name in _RENDERERS_WITHOUT_THINKING_SUPPORT:
        pytest.skip(f"{renderer_name} doesn't support ThinkingPart content")
    if has_thinking_content and renderer_name in _RENDERERS_WITH_THINKING_STRIPPING:
        pytest.skip(f"{renderer_name} strips thinking, so a produced turn cannot round-trip")
    if _conversation_has_tools(messages) and renderer_name in _RENDERERS_WITHOUT_TOOL_SUPPORT:
        pytest.skip(f"{renderer_name} doesn't support tool calling")
    if renderer_name in _RENDERERS_WITH_DIFFERENT_SUPERVISED_GEN_HEADERS:
        pytest.skip(f"{renderer_name} has different headers for supervised vs generation")

    examples = renderer.build_supervised_examples(
        messages, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    assistants = [idx for idx, m in enumerate(messages) if m["role"] == "assistant"]
    assert len(examples) == len(assistants)

    for idx, (model_input, weights) in zip(assistants, examples):
        tokens = model_input.to_ints()
        trained = [w > 0 for w in weights.tolist()]
        assert True in trained, f"example for message {idx} trains nothing"
        observation = tokens[: trained.index(True)]
        assert observation == renderer.build_generation_prompt(messages[:idx]).to_ints(), (
            f"example for message {idx} does not start where that turn was sampled"
        )


# Renderers whose generation prompt ends in a prefill, so the observation/action boundary is
# something a renderer can get wrong without changing a single token.
_RENDERERS_WITH_A_GENERATION_PREFILL = [
    ("moonshotai/Kimi-K2-Thinking", "kimi_k2"),
    ("moonshotai/Kimi-K2.5", "kimi_k25"),
]


@pytest.mark.parametrize("model_name,renderer_name", _CONSISTENCY_RENDERERS)
def test_a_caller_prefill_composes_with_the_format_one(model_name: str, renderer_name: str):
    """`prefill` is the caller's slot; a format's own prefill must not consume it.

    Renderers whose prompt ends in `<think>` write it through that same parameter, so one of
    them defaulted rather than composed: any caller passing a prefill silently turned thinking
    mode off.
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)
    messages = [Message(role="user", content="q")]

    plain = cast(str, tokenizer.decode(renderer.build_generation_prompt(messages).to_ints()))
    prefilled = cast(
        str, tokenizer.decode(renderer.build_generation_prompt(messages, prefill="Sure").to_ints())
    )

    assert prefilled == plain + "Sure", (
        f"{renderer_name} did not append the caller's prefill to its own prompt:\n"
        f"  without: {plain!r}\n  with:    {prefilled!r}"
    )


@pytest.mark.parametrize("conversation_fn", _CONSISTENCY_CONVERSATIONS)
@pytest.mark.parametrize("model_name,renderer_name", _CONSISTENCY_RENDERERS)
def test_last_assistant_turn_observes_the_prefill_too(
    model_name: str, renderer_name: str, conversation_fn
):
    """LAST_ASSISTANT_TURN stops training where LAST_ASSISTANT_MESSAGE does.

    The two modes weight different amounts -- a turn can span several messages -- but both are
    sampled from the prompt for the conversation up to the last user message, so both must
    observe its prefill. Only LAST_ASSISTANT_MESSAGE was covered, which let the boundary move
    here without changing a token or failing a test.
    """
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)
    messages = conversation_fn()

    last_user = max((idx for idx, m in enumerate(messages) if m["role"] == "user"), default=-1)
    if last_user + 1 >= len(messages) or messages[last_user + 1]["role"] != "assistant":
        pytest.skip("no assistant turn after the last user message")
    if len(messages) - (last_user + 1) > 1 and not renderer.has_extension_property:
        # A turn spanning several messages needs one example per message, which is what
        # build_supervised_examples is for; a single sequence cannot show them all.
        pytest.skip("multi-message turn on a renderer that does not extend")
    if _conversation_has_tools(messages) and renderer_name in _RENDERERS_WITHOUT_TOOL_SUPPORT:
        pytest.skip(f"{renderer_name} doesn't support tool calling")
    if any(has_thinking(m["content"]) for m in messages) and (
        renderer_name in _RENDERERS_WITHOUT_THINKING_SUPPORT
        or renderer_name in _RENDERERS_WITH_THINKING_STRIPPING
    ):
        pytest.skip(f"{renderer_name} cannot round-trip thinking here")
    if renderer_name in _RENDERERS_WITH_DIFFERENT_SUPERVISED_GEN_HEADERS:
        pytest.skip(f"{renderer_name} has different headers for supervised vs generation")

    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_TURN
    )
    tokens = model_input.to_ints()
    trained = [w > 0 for w in weights.tolist()]
    if True not in trained:
        pytest.skip("nothing trained")
    observation = tokens[: trained.index(True)]

    assert observation == renderer.build_generation_prompt(messages[: last_user + 1]).to_ints()


@pytest.mark.parametrize("conversation_fn", _CONSISTENCY_CONVERSATIONS)
@pytest.mark.parametrize("model_name,renderer_name", _CONSISTENCY_RENDERERS)
def test_supervised_generation_parse_consistency(
    model_name: str, renderer_name: str, conversation_fn
):
    """Test consistency between build_supervised_example, build_generation_prompt, and parse_response.

    For train_on_what=LAST_ASSISTANT_MESSAGE, this test verifies:
    1. The supervised example produces weights like 000...0111...1
    2. Split tokens into (ob, ac) based on weights
    3. ob == build_generation_prompt(messages[:-1]).to_ints()
    4. parse_response(ac) returns the final message

    This ensures that:
    - The observation tokens match what the model would see at generation time
    - The action tokens can be parsed back to the original message
    """
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    messages = conversation_fn()

    # Check if this combination is supported based on actual message content
    def has_thinking(msgs):
        for m in msgs:
            content = m["content"]
            if isinstance(content, list):
                for p in content:
                    if p.get("type") == "thinking":
                        return True
        return False

    def has_tools(msgs):
        return any("tool_calls" in m or m["role"] == "tool" for m in msgs)

    has_thinking_content = has_thinking(messages)
    has_tool_content = has_tools(messages)

    if has_thinking_content and renderer_name in _RENDERERS_WITHOUT_THINKING_SUPPORT:
        pytest.skip(f"{renderer_name} doesn't support ThinkingPart content")
    if has_thinking_content and renderer_name in _RENDERERS_WITH_THINKING_STRIPPING:
        pytest.skip(f"{renderer_name} strips thinking content, breaking roundtrip consistency")
    if has_tool_content and renderer_name in _RENDERERS_WITHOUT_TOOL_SUPPORT:
        pytest.skip(f"{renderer_name} doesn't support tool calling")
    if renderer_name in _RENDERERS_WITH_DIFFERENT_SUPERVISED_GEN_HEADERS:
        pytest.skip(
            f"{renderer_name} has different headers for supervised (</think>) vs generation (<think>)"
        )
    assert len(messages) >= 2, "Need at least 2 messages for this test"
    assert messages[-1]["role"] == "assistant", "Last message must be assistant"

    prefix_messages = messages[:-1]
    final_message = messages[-1]

    # Build supervised example
    from tinker_cookbook.renderers import TrainOnWhat

    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    sup_tokens = model_input.to_ints()
    weights_list = weights.tolist()

    # Split into observation and action
    ob, ac = _split_by_weights(sup_tokens, weights_list)

    # Build generation prompt for prefix
    gen_prompt = renderer.build_generation_prompt(prefix_messages)
    gen_tokens = gen_prompt.to_ints()

    # Check 1: Observation should match generation prompt
    ob_matches_gen = ob == gen_tokens
    if not ob_matches_gen:
        # Find where they diverge
        min_len = min(len(ob), len(gen_tokens))
        diverge_idx = min_len
        for i in range(min_len):
            if ob[i] != gen_tokens[i]:
                diverge_idx = i
                break

        ob_decoded = tokenizer.decode(ob)
        gen_decoded = tokenizer.decode(gen_tokens)

        # Show the discrepancy
        raise AssertionError(
            f"Observation tokens do not match generation prompt for {renderer_name}.\n"
            f"Divergence at token {diverge_idx}:\n"
            f"  ob[{diverge_idx}:]:  {ob[diverge_idx : diverge_idx + 10]} = {tokenizer.decode(ob[diverge_idx : diverge_idx + 10])!r}\n"
            f"  gen[{diverge_idx}:]: {gen_tokens[diverge_idx : diverge_idx + 10]} = {tokenizer.decode(gen_tokens[diverge_idx : diverge_idx + 10])!r}\n"
            f"\nFull observation ({len(ob)} tokens):\n{ob_decoded!r}\n"
            f"\nFull generation prompt ({len(gen_tokens)} tokens):\n{gen_decoded!r}"
        )

    # Check 2: Parse the action tokens
    parsed_message, termination = renderer.parse_response(ac)

    # Check parse success
    assert termination.is_clean, (
        f"Failed to parse action tokens for {renderer_name}.\n"
        f"Action tokens: {ac}\n"
        f"Decoded: {tokenizer.decode(ac)!r}\n"
        f"Parsed message: {parsed_message}"
    )

    # Check 3: Parsed content should match final message content
    # Normalize both to list form for comparison (handles string vs list[TextPart])
    parsed_normalized = ensure_list(parsed_message["content"])
    expected_normalized = ensure_list(final_message["content"])
    assert parsed_normalized == expected_normalized, (
        f"Parsed content does not match final message for {renderer_name}.\n"
        f"Expected: {expected_normalized!r}\n"
        f"Got: {parsed_normalized!r}"
    )


# =============================================================================
# EOT Parsing Tests
# =============================================================================


@pytest.mark.parametrize(
    "model_name,renderer_name",
    [
        ("Qwen/Qwen3-8B", "qwen3"),
        ("Qwen/Qwen3-8B", "qwen3_disable_thinking"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking"),
        ("Qwen/Qwen3.8-27B", "qwen3_8_xhigh_reasoning"),
        ("Qwen/Qwen3.8-27B", "qwen3_8_disable_thinking"),
        ("meta-llama/Llama-3.1-8B-Instruct", "llama3"),
        # deepseekv3 defaults to non-thinking, deepseekv3_thinking is thinking mode
        ("deepseek-ai/DeepSeek-V3.1", "deepseekv3"),
        ("deepseek-ai/DeepSeek-V3.1", "deepseekv3_thinking"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1_disable_thinking"),
        ("openai/gpt-oss-20b", "gpt_oss_medium_reasoning"),
        ("moonshotai/Kimi-K2-Thinking", "kimi_k2"),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron3"),
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron3_disable_thinking"),
        ("zai-org/GLM-5.3", "glm5_3_max_reasoning"),
        ("zai-org/GLM-5.3", "glm5_3_low_reasoning"),
    ],
)
def test_eot_parsing(model_name: str, renderer_name: str):
    """Test EOT token parsing behavior for different renderers using real tokenizers."""
    skip_if_deepseek_tokenizer_bug(model_name)
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    # Get the appropriate EOT token for each renderer
    # Note: DeepSeek uses full-width pipes (｜) not ASCII pipes (|)
    eot_tokens = {
        "llama3": "<|eot_id|>",
        "qwen3": "<|im_end|>",
        "qwen3_disable_thinking": "<|im_end|>",
        "qwen3_5": "<|im_end|>",
        "qwen3_5_disable_thinking": "<|im_end|>",
        "qwen3_8_xhigh_reasoning": "<|im_end|>",
        "qwen3_8_disable_thinking": "<|im_end|>",
        "deepseekv3": "<｜end▁of▁sentence｜>",  # Full-width pipes
        "deepseekv3_thinking": "<｜end▁of▁sentence｜>",  # Full-width pipes
        "deepseekv3_disable_thinking": "<｜end▁of▁sentence｜>",  # Full-width pipes (alias)
        "deepseekv4_1": "<｜end▁of▁sentence｜>",
        "deepseekv4_1_disable_thinking": "<｜end▁of▁sentence｜>",
        "gpt_oss_medium_reasoning": "<|return|>",
        "kimi_k2": "<|im_end|>",
        "nemotron3": "<|im_end|>",
        "nemotron3_disable_thinking": "<|im_end|>",
        # GLM-5.3 has no dedicated end-of-turn token; the model emits the next
        # role token (<|user|> after a normal reply).
        "glm5_3_max_reasoning": "<|user|>",
        "glm5_3_low_reasoning": "<|user|>",
    }
    eot_token = eot_tokens.get(renderer_name)
    if eot_token is None:
        raise ValueError(f"Unknown renderer: {renderer_name}")

    # Test case 1: Normal case with single EOT - should parse correctly
    test_response_with_eot = f"53 + 18 = 71{eot_token}"
    response_tokens = tokenizer.encode(test_response_with_eot, add_special_tokens=False)

    message, termination = renderer.parse_response(response_tokens)
    assert message["role"] == "assistant"
    assert message["content"] == "53 + 18 = 71"
    assert termination.is_stop_sequence

    # Test case 2: No EOT token - should be malformed
    test_response_no_eot = "53 + 18 = 71"
    response_tokens_no_eot = tokenizer.encode(test_response_no_eot, add_special_tokens=False)

    message, termination = renderer.parse_response(response_tokens_no_eot)
    assert message["role"] == "assistant"
    assert message["content"] == "53 + 18 = 71"
    assert not termination.is_clean

    # Test case 3: Double EOT token - should raise ValueError
    test_response_double_eot = f"53 + 18 = 71{eot_token}{eot_token}"
    response_tokens_double_eot = tokenizer.encode(
        test_response_double_eot, add_special_tokens=False
    )

    with pytest.raises(ValueError, match=r"expected .* 1"):
        _ = renderer.parse_response(response_tokens_double_eot)


# =============================================================================
# No User Messages Edge Case Tests
# =============================================================================


@pytest.mark.parametrize(
    "model_name,renderer_name",
    [
        ("meta-llama/Llama-3.1-8B-Instruct", "llama3"),
        ("Qwen/Qwen3-8B", "qwen3"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5"),
        ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_disable_thinking"),
        ("Qwen/Qwen3.8-27B", "qwen3_8_xhigh_reasoning"),
        ("deepseek-ai/DeepSeek-V3.1", "deepseekv3"),
        ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseekv4_1"),
        ("zai-org/GLM-5.3", "glm5_3_max_reasoning"),
    ],
)
def test_supervised_example_no_user_messages(model_name: str, renderer_name: str):
    """Test that build_supervised_example doesn't crash when there are no user messages.

    Regression test: previously, `max(idx for ... if role == 'user')` raised ValueError
    on an empty sequence when no user messages were present. Now uses `default=-1`.
    With LAST_ASSISTANT_MESSAGE and no user messages, all assistant tokens should be trained on
    (since every message is "after the last user").
    """
    tokenizer = get_tokenizer(model_name)
    renderer = get_renderer(renderer_name, tokenizer)

    messages: list[Message] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "assistant", "content": "Hello! How can I help you?"},
    ]

    # Should not raise ValueError
    model_input, weights = renderer.build_supervised_example(
        messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    tokens = model_input.to_ints()

    assert len(tokens) > 0, "Should produce non-empty token sequence"
    assert len(weights) == len(tokens), "Weights should match token count"

    # With no user messages, the assistant message is "after the last user" (last_user_idx == -1),
    # so the assistant tokens should have weight=1
    assert any(w > 0 for w in weights.tolist()), (
        "At least some tokens should have non-zero weight for LAST_ASSISTANT_MESSAGE with no user messages"
    )


# =============================================================================
# Sequence Extension Property Tests
# =============================================================================


def _verify_extension_property(renderer, messages: list[Message], tokenizer):
    """
    Verify the sequence extension property for multi-turn conversations.

    The extension property holds when the full sequence at timestep t (observation + action)
    is a prefix of the observation at timestep t+1. This enables KV-cache reuse and O(T)
    compute scaling for T-turn trajectories.

    For a conversation [user1, asst1, user2, asst2, ...], we check:
    - (prompt_before_asst1 + asst1_completion) is prefix of prompt_before_asst2
    - (prompt_before_asst2 + asst2_completion) is prefix of prompt_before_asst3
    - etc.

    The "completion" for an assistant message is how it would be rendered as the model's
    output (with thinking, tool calls, etc.), not how it appears in history (where thinking
    might be stripped).
    """
    # Find all assistant message indices
    assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]

    if len(assistant_indices) < 2:
        return  # Need at least 2 assistant messages to test extension

    # Build sequences for comparison
    # seq[i] = observation before assistant i + completion for assistant i
    # We check if seq[i] is a prefix of observation before assistant i+1
    for i in range(len(assistant_indices) - 1):
        asst_idx = assistant_indices[i]
        next_asst_idx = assistant_indices[i + 1]

        # Build the assistant's completion - we need to render the assistant message
        # as it would appear when generated (with thinking preserved), not as it
        # would appear in history. We do this by building a supervised example and
        # extracting the tokens after the prompt.
        messages_through_asst = messages[: asst_idx + 1]
        model_input_through_asst, _ = renderer.build_supervised_example(messages_through_asst)
        seq_through_asst = model_input_through_asst.to_ints()

        # Build prompt before the next assistant message (observation_{t+1})
        context_before_next = messages[:next_asst_idx]
        prompt_before_next = renderer.build_generation_prompt(context_before_next).to_ints()

        # Check if seq_through_asst is a prefix of prompt_before_next
        is_prefix = prompt_before_next[: len(seq_through_asst)] == seq_through_asst
        if not is_prefix:
            # Decode for debugging
            seq_str = tokenizer.decode(seq_through_asst)
            next_prompt_str = tokenizer.decode(prompt_before_next)
            # Find where they diverge
            diverge_idx = 0
            for j in range(min(len(seq_through_asst), len(prompt_before_next))):
                if seq_through_asst[j] != prompt_before_next[j]:
                    diverge_idx = j
                    break
            else:
                diverge_idx = min(len(seq_through_asst), len(prompt_before_next))

            raise AssertionError(
                f"Extension property violated between assistant {i} and {i + 1}.\n"
                f"Full sequence through asst {i} (len={len(seq_through_asst)}) is NOT a prefix "
                f"of prompt before asst {i + 1} (len={len(prompt_before_next)}).\n"
                f"Divergence at token {diverge_idx}:\n"
                f"  Seq through asst[{diverge_idx}:]: {seq_through_asst[diverge_idx : diverge_idx + 10]}\n"
                f"  Next prompt[{diverge_idx}:]:      {prompt_before_next[diverge_idx : diverge_idx + 10]}\n"
                f"Sequence through assistant: {seq_str}\n"
                f"Next prompt: {next_prompt_str}"
            )


# Test extension property actually holds for renderers that claim it
# Format: (model_name, renderer_name_or_class, renderer_kwargs, conversation_fn)
# If renderer_name_or_class is a string, use get_renderer; if a class, instantiate directly
_EXTENSION_PROPERTY_TEST_PARAMS = [
    # Llama3 with basic multi-turn (tool calling not supported - see llama3.py docstring)
    ("meta-llama/Llama-3.1-8B-Instruct", "llama3", {}, get_basic_4turn_conversation),
    # RoleColon with basic multi-turn (doesn't support tools)
    ("meta-llama/Llama-3.1-8B-Instruct", "role_colon", {}, get_basic_4turn_conversation),
    # Qwen3 Instruct with basic multi-turn
    ("Qwen/Qwen3-8B", "qwen3_instruct", {}, get_basic_4turn_conversation),
    # Qwen3 Instruct with tool calls
    ("Qwen/Qwen3-8B", "qwen3_instruct", {}, get_multiturn_tool_conversation),
    # Qwen3 with strip_thinking_from_history=False (preserves thinking)
    (
        "Qwen/Qwen3-8B",
        Qwen3Renderer,
        {"strip_thinking_from_history": False},
        get_multiturn_thinking_conversation,
    ),
    # Qwen3.5 and Qwen3.8 are intentionally absent: they can preserve thinking in
    # history but do not claim has_extension_property — a no-reasoning turn's closed
    # empty block token-merges differently from the open-think prompt. Their behavioral
    # extension guarantees are covered in qwen3_test.py and qwen3_8_test.py.
    # DeepSeek non-thinking with basic multi-turn
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3", {}, get_basic_4turn_conversation),
    # DeepSeek non-thinking with tool calls
    ("deepseek-ai/DeepSeek-V3.1", "deepseekv3", {}, get_multiturn_tool_conversation),
    # DeepSeek with strip_thinking_from_history=False (preserves thinking)
    (
        "deepseek-ai/DeepSeek-V3.1",
        DeepSeekV3ThinkingRenderer,
        {"strip_thinking_from_history": False},
        get_multiturn_thinking_conversation,
    ),
    # DeepSeek with strip_thinking_from_history=False + tool calls
    (
        "deepseek-ai/DeepSeek-V3.1",
        DeepSeekV3ThinkingRenderer,
        {"strip_thinking_from_history": False},
        get_multiturn_thinking_and_tool_conversation,
    ),
    # DeepSeek V4.1 chat mode
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_disable_thinking",
        {},
        get_basic_4turn_conversation,
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_disable_thinking",
        {},
        get_multiturn_tool_conversation,
    ),
    # DeepSeek V4.1 preserve thinking
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_preserve_thinking",
        {},
        get_multiturn_thinking_conversation,
    ),
    (
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseekv4_1_preserve_thinking",
        {},
        get_multiturn_thinking_and_tool_conversation,
    ),
    # GLM-5.3 default (strip_thinking_from_history=False) preserves thinking
    (
        "zai-org/GLM-5.3",
        Glm5_3Renderer,
        {},
        get_multiturn_thinking_conversation,
    ),
    # GLM-5.3 default + tool calls
    (
        "zai-org/GLM-5.3",
        Glm5_3Renderer,
        {},
        get_multiturn_thinking_and_tool_conversation,
    ),
]


@pytest.mark.parametrize(
    "model_name,renderer_name_or_class,renderer_kwargs,conversation_fn",
    _EXTENSION_PROPERTY_TEST_PARAMS,
)
def test_extension_property_holds(
    model_name, renderer_name_or_class, renderer_kwargs, conversation_fn
):
    """
    Test that renderers with has_extension_property=True actually satisfy the property.
    For each conversation, verify that build_generation_prompt at successive assistant
    turns produces token sequences where each is a prefix of the next.
    """
    tokenizer = get_tokenizer(model_name)

    if isinstance(renderer_name_or_class, str):
        renderer = get_renderer(renderer_name_or_class, tokenizer)
    else:
        renderer = renderer_name_or_class(tokenizer, **renderer_kwargs)

    assert renderer.has_extension_property, (
        f"Expected {renderer_name_or_class} to have has_extension_property=True"
    )

    messages = conversation_fn()
    _verify_extension_property(renderer, messages, tokenizer)


def test_extension_property_breaks_when_expected():
    """
    Verify that extension property actually breaks for renderers that strip thinking.
    This confirms our test helper can detect violations.
    """
    tokenizer = get_tokenizer("Qwen/Qwen3-8B")
    renderer = Qwen3Renderer(tokenizer, strip_thinking_from_history=True)

    assert not renderer.has_extension_property, "Default Qwen3Renderer should NOT have extension"

    messages = get_multiturn_thinking_conversation()

    # Extension should break - expect an assertion error
    with pytest.raises(AssertionError, match="Extension property violated"):
        _verify_extension_property(renderer, messages, tokenizer)


@pytest.fixture
def cleanup_custom_renderer():
    """Fixture to ensure custom renderers are cleaned up after tests."""
    registered_names: list[str] = []
    yield registered_names
    # Cleanup: unregister any renderers that were registered during the test
    for name in registered_names:
        unregister_renderer(name)


def test_register_and_get_custom_renderer(cleanup_custom_renderer):
    """Test that a custom renderer can be registered and retrieved via get_renderer."""
    custom_name = "_test_custom_renderer_abc123"
    cleanup_custom_renderer.append(custom_name)

    # Should not be registered initially
    assert not is_renderer_registered(custom_name)

    # Create a simple factory that returns a Qwen3Renderer
    def custom_factory(tokenizer, image_processor=None):
        return Qwen3Renderer(tokenizer)

    # Register the custom renderer
    register_renderer(custom_name, custom_factory)

    # Should now be registered
    assert is_renderer_registered(custom_name)
    names = get_registered_renderer_names()
    assert custom_name in names

    # Verify it can be retrieved
    tokenizer = get_tokenizer("Qwen/Qwen3-8B")
    renderer = get_renderer(custom_name, tokenizer)

    assert isinstance(renderer, Qwen3Renderer)

    unregister_renderer(custom_name)

    with pytest.raises(ValueError, match="Unknown renderer"):
        renderer = get_renderer(custom_name, tokenizer)


@pytest.fixture
def cleanup_custom_tokenizer():
    """Fixture to ensure custom tokenizers are cleaned up after tests."""
    registered_names: list[str] = []
    yield registered_names
    # Cleanup: unregister any tokenizers that were registered during the test
    for name in registered_names:
        unregister_tokenizer(name)


def test_register_and_get_custom_tokenizer(cleanup_custom_tokenizer):
    """Test that a custom tokenizer can be registered and retrieved via get_tokenizer."""
    custom_name = "_test_custom_tokenizer_abc123"
    cleanup_custom_tokenizer.append(custom_name)

    # Should not be registered initially
    assert not is_tokenizer_registered(custom_name)

    # Create a simple factory that returns an existing tokenizer
    real_tokenizer = get_tokenizer("Qwen/Qwen3-8B")

    def custom_factory():
        return real_tokenizer

    # Register the custom tokenizer
    register_tokenizer(custom_name, custom_factory)

    # Should now be registered
    assert is_tokenizer_registered(custom_name)
    names = get_registered_tokenizer_names()
    assert custom_name in names

    # Verify it can be retrieved
    tokenizer = get_tokenizer(custom_name)
    assert tokenizer is real_tokenizer

    # Unregister and verify it falls back to HF (which will fail for fake name)
    unregister_tokenizer(custom_name)
    assert not is_tokenizer_registered(custom_name)


# ---------------------------------------------------------------------------
# format_content_as_string – image and unknown-type handling
# ---------------------------------------------------------------------------


class TestFormatContentAsStringImages:
    def test_image_pil_object(self) -> None:
        content: list[ContentPart] = [ImagePart(type="image", image=Image.new("RGB", (10, 10)))]
        assert format_content_as_string(content) == "<image>Image(10x10, RGB)</image>"

    def test_image_string_url(self) -> None:
        content: list[ContentPart] = [ImagePart(type="image", image="https://example.com/img.png")]
        assert format_content_as_string(content) == "<image>https://example.com/img.png</image>"

    def test_mixed_content(self) -> None:
        content = [
            TextPart(type="text", text="Before"),
            ImagePart(type="image", image=Image.new("RGB", (20, 15))),
            TextPart(type="text", text="After"),
        ]
        assert (
            format_content_as_string(content) == "Before\n<image>Image(20x15, RGB)</image>\nAfter"
        )

    def test_custom_separator(self) -> None:
        content = [
            TextPart(type="text", text="A"),
            ImagePart(type="image", image=Image.new("RGBA", (5, 5))),
            TextPart(type="text", text="B"),
        ]
        assert (
            format_content_as_string(content, separator=" | ")
            == "A | <image>Image(5x5, RGBA)</image> | B"
        )

    def test_unknown_type_raises(self) -> None:
        content: list[ContentPart] = [{"type": "audio", "data": b"..."}]  # type: ignore[list-item]
        with pytest.raises(RendererError, match="Unknown content part type: audio"):
            format_content_as_string(content)
