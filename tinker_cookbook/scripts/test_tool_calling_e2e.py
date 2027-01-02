#!/usr/bin/env python3
"""
End-to-end test script for tool calling across different model families.

This script queries production models with tool-calling prompts and verifies
that tool calls are correctly rendered, generated, and parsed.

NOT a unit test - requires API access and queries real models.

Usage:
    uv run python tinker_cookbook/scripts/test_tool_calling_e2e.py [--model MODEL_NAME]
"""

import argparse
import asyncio

import tinker
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Renderer

from tinker_cookbook.messages import Message, ToolSpec
from tinker_cookbook.parsing import ParseTermination, decoded_reply, finished_parts, parse_reply
from tinker_cookbook.third_party.tml_renderers_compat import (
    conversation_prefix_with_tools,
    tinker_messages_to_message_list,
)

# Sample tool specifications
SAMPLE_TOOLS: list[ToolSpec] = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name, e.g. 'San Francisco'"},
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit",
                },
            },
            "required": ["location"],
        },
    },
    {
        "name": "calculate",
        "description": "Perform a mathematical calculation",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Math expression to evaluate"},
            },
            "required": ["expression"],
        },
    },
]


# Model configurations for testing: (model name, renderer)
MODEL_CONFIGS: list[tuple[str, Renderer]] = [
    ("Qwen/Qwen3.6-35B-A3B", renderers.Qwen36.disable_thinking()),
    ("Qwen/Qwen3.5-9B", renderers.Qwen35.disable_thinking()),
    # DeepSeek-V3.1 is not here: its renderer cannot declare tools.
    ("deepseek-ai/DeepSeek-V4.1-Flash", renderers.DeepSeekV41()),
    ("moonshotai/Kimi-K2.6", renderers.KimiK25.disable_thinking()),
    ("openai/gpt-oss-120b", renderers.GptOss.medium()),
]


def print_result(
    model_name: str,
    success: bool,
    message: Message,
    raw_response: str,
):
    """Print formatted test result."""
    status = "✓" if success else "✗"
    print(f"\n{'=' * 60}")
    print(f"{status} {model_name}")
    print(f"{'=' * 60}")

    if "tool_calls" in message and message["tool_calls"]:  # noqa: RUF019
        print(f"Tool calls found: {len(message['tool_calls'])}")
        for i, tc in enumerate(message["tool_calls"]):
            print(f"  [{i}] {tc.function.name}({tc.function.arguments})")
    else:
        print("No tool calls found")

    print(f"\nContent: {message.get('content', '')[:200]}...")
    print(f"\nRaw response (first 500 chars):\n{raw_response[:500]}")


async def test_model(
    service_client: tinker.ServiceClient,
    model_name: str,
    renderer: Renderer,
    tools: list[ToolSpec],
    system_prompt: str,
    user_prompt: str,
) -> tuple[bool, Message, str]:
    """
    Test tool calling for a single model.

    Returns:
        Tuple of (success, parsed_message, raw_response)
    """
    print(f"\nTesting {model_name}...")

    prefix_messages = conversation_prefix_with_tools(tools, system_prompt)
    messages: list[Message] = prefix_messages + [{"role": "user", "content": user_prompt}]

    spans, parser = renderer.render_for_completion(tinker_messages_to_message_list(messages))
    prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
    stop_sequences = renderer.stop()

    # Create sampling client
    sampling_client = service_client.create_sampling_client(base_model=model_name).result()
    result = await sampling_client.sample(
        prompt=prompt,
        num_samples=1,
        sampling_params=tinker.SamplingParams(
            stop=stop_sequences,
            max_tokens=512,
            temperature=0.0,  # Deterministic for testing
        ),
    )

    # Parse response
    response_tokens = result.sequences[0].tokens
    raw_response = renderer.tokenizer.decode(response_tokens)
    try:
        message, termination = parse_reply(parser, response_tokens), ParseTermination.STOP_SEQUENCE
    except ValueError as e:
        partial = finished_parts(renderer, response_tokens, e)
        if partial is not None:
            message, termination = partial, ParseTermination.STOP_SEQUENCE
        else:
            message, termination = (
                decoded_reply(renderer, response_tokens),
                ParseTermination.MALFORMED,
            )

    # Check if we got tool calls
    has_tool_calls = "tool_calls" in message and len(message.get("tool_calls", [])) > 0
    success = termination.is_stop_sequence and has_tool_calls

    return success, message, raw_response


async def main():
    parser = argparse.ArgumentParser(description="Test tool calling across models")
    parser.add_argument(
        "--model",
        type=str,
        help="Specific model to test (default: test all)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What's the weather like in San Francisco?",
        help="User prompt to send",
    )
    args = parser.parse_args()

    # Filter models if specific one requested
    configs = MODEL_CONFIGS
    if args.model:
        configs = [c for c in configs if args.model in c[0]]
        if not configs:
            print(f"No matching model found for: {args.model}")
            print(f"Available models: {[name for name, _ in MODEL_CONFIGS]}")
            return

    print("=" * 60)
    print("Tool Calling End-to-End Test")
    print("=" * 60)
    print(f"User prompt: {args.prompt}")
    print(f"Models to test: {[name for name, _ in configs]}")

    # Create service client (shared across all model tests)
    service_client = tinker.ServiceClient()

    system_prompt = "You are a helpful assistant."
    results = []
    for model_name, renderer in configs:
        try:
            success, message, raw_response = await test_model(
                service_client=service_client,
                model_name=model_name,
                renderer=renderer,
                tools=SAMPLE_TOOLS,
                system_prompt=system_prompt,
                user_prompt=args.prompt,
            )
            print_result(model_name, success, message, raw_response)
            results.append((model_name, success))
        except Exception as e:
            print(f"\n✗ {model_name}: Error - {e}")
            results.append((model_name, False))

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    passed = sum(1 for _, s in results if s)
    total = len(results)
    print(f"Passed: {passed}/{total}")
    for model, success in results:
        status = "✓" if success else "✗"
        print(f"  {status} {model}")


if __name__ == "__main__":
    asyncio.run(main())
