"""Tests for the LiteLLM integration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from tml_renderers import renderers
from tml_renderers import tinker as tml_tinker

from tinker_cookbook.messages import Message, ToolCall, TrainOnWhat, get_text_content
from tinker_cookbook.parsing import ParseTermination
from tinker_cookbook.supervised.data import build_supervised_examples
from tinker_cookbook.third_party.litellm.provider import (
    _extract_sampling_params,
    _prepare_messages_with_tools,
    _sample_chat_completion,
    _sampling_result_to_chat_completion_dict,
    _SamplingResult,
)
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list

RENDERER = renderers.Qwen35.disable_thinking()
SEARCH_TOOLS = [
    {"type": "function", "function": {"name": "search", "description": "Search", "parameters": {}}}
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@dataclass
class FakeSampledSequence:
    tokens: list[int]
    logprobs: list[float] | None
    stop_reason: str = "stop"


@dataclass
class FakeSampleResponse:
    sequences: list[FakeSampledSequence]


def _sampled_reply(text: str) -> list[int]:
    """The tokens RENDERER samples for an assistant reply ``text``: its trained SFT target."""
    convo: list[Message] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": text},
    ]
    [(model_input, weights)] = build_supervised_examples(
        convo,
        RENDERER,
        TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    return [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]


def _sampling_client(reply: list[int]) -> MagicMock:
    client = MagicMock()
    client.sample = AsyncMock(
        return_value=FakeSampleResponse(
            sequences=[FakeSampledSequence(tokens=reply, logprobs=[0.0] * len(reply))]
        )
    )
    return client


def _make_sampling_result(
    *,
    prompt_tokens: list[int] | None = None,
    completion_tokens: list[int] | None = None,
    content: str = "Hello!",
    termination: ParseTermination = ParseTermination.STOP_SEQUENCE,
    tool_calls: list[ToolCall] | None = None,
) -> _SamplingResult:
    """Build a fake _SamplingResult.

    Pass ``termination`` directly to drive any ParseTermination state
    (including ``EOS``, which provider tests may want to assert mapping
    semantics for).
    """
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return _SamplingResult(
        prompt_token_ids=prompt_tokens or [1, 2, 3],
        completion_token_ids=completion_tokens or [4, 5, 6],
        logprobs=[0.1, 0.2, 0.3],
        parsed_message=msg,  # type: ignore[arg-type]
        termination=termination,
        model_name="tinker/test-model",
    )


# ---------------------------------------------------------------------------
# _extract_sampling_params
# ---------------------------------------------------------------------------


class TestExtractSamplingParams:
    def test_all_params(self) -> None:
        params = _extract_sampling_params(
            {
                "temperature": 0.5,
                "max_tokens": 256,
                "top_p": 0.9,
                "top_k": 50,
                "stop": ["STOP"],
                "irrelevant_param": True,
            }
        )
        assert params == {
            "temperature": 0.5,
            "max_tokens": 256,
            "top_p": 0.9,
            "top_k": 50,
            "stop": ["STOP"],
        }

    def test_max_completion_tokens(self) -> None:
        params = _extract_sampling_params({"max_completion_tokens": 128})
        assert params == {"max_tokens": 128}

    def test_empty(self) -> None:
        assert _extract_sampling_params({}) == {}


# ---------------------------------------------------------------------------
# _prepare_messages_with_tools
# ---------------------------------------------------------------------------


class TestPrepareMessagesWithTools:
    def test_extracts_system_message(self) -> None:
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hi"},
        ]

        result = _prepare_messages_with_tools(messages, SEARCH_TOOLS)  # type: ignore[arg-type]

        assert [m["role"] for m in result] == ["tool_declare", "system", "user"]
        assert result[1]["content"] == "Be helpful."
        assert json.loads(str(result[0]["content"]))[0]["function"]["name"] == "search"

    def test_no_system_message(self) -> None:
        messages = [{"role": "user", "content": "Hi"}]

        result = _prepare_messages_with_tools(messages, SEARCH_TOOLS)  # type: ignore[arg-type]

        assert [m["role"] for m in result] == ["tool_declare", "user"]


# ---------------------------------------------------------------------------
# _sampling_result_to_chat_completion_dict
# ---------------------------------------------------------------------------


class TestSamplingResultToDict:
    def test_basic_response(self) -> None:
        result = _make_sampling_result(content="Hi there!")
        d = _sampling_result_to_chat_completion_dict(result)

        assert d["object"] == "chat.completion"
        assert d["model"] == "tinker/test-model"
        assert len(d["choices"]) == 1
        assert d["choices"][0]["message"]["content"] == "Hi there!"
        assert d["choices"][0]["message"]["role"] == "assistant"
        assert d["choices"][0]["finish_reason"] == "stop"
        assert d["usage"]["prompt_tokens"] == 3
        assert d["usage"]["completion_tokens"] == 3

    def test_parse_failure_gives_length_finish(self) -> None:
        result = _make_sampling_result(termination=ParseTermination.MALFORMED)
        d = _sampling_result_to_chat_completion_dict(result)
        assert d["choices"][0]["finish_reason"] == "length"

    def test_tool_calls_in_response(self) -> None:
        tc = ToolCall(
            function=ToolCall.FunctionBody(name="search", arguments='{"q": "test"}'),
            id="call_abc",
        )
        result = _make_sampling_result(tool_calls=[tc])
        d = _sampling_result_to_chat_completion_dict(result)

        assert d["choices"][0]["finish_reason"] == "tool_calls"
        tool_calls = d["choices"][0]["message"]["tool_calls"]
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "search"
        assert tool_calls[0]["id"] == "call_abc"

    def test_tool_call_without_id_gets_generated(self) -> None:
        tc = ToolCall(
            function=ToolCall.FunctionBody(name="search", arguments="{}"),
            id=None,
        )
        result = _make_sampling_result(tool_calls=[tc])
        d = _sampling_result_to_chat_completion_dict(result)
        assert d["choices"][0]["message"]["tool_calls"][0]["id"] == "call_0"

    def test_list_content_formatted_as_string(self) -> None:
        result = _make_sampling_result()
        result.parsed_message["content"] = [
            {"type": "text", "text": "Hello "},
            {"type": "text", "text": "world!"},
        ]
        d = _sampling_result_to_chat_completion_dict(result)
        assert d["choices"][0]["message"]["content"] == "Hello \nworld!"


# ---------------------------------------------------------------------------
# _sample_chat_completion
# ---------------------------------------------------------------------------


class TestSampleChatCompletion:
    @pytest.mark.asyncio
    async def test_basic_flow(self) -> None:
        reply = _sampled_reply("response")
        sampling_client = _sampling_client(reply)

        result = await _sample_chat_completion(
            sampling_client=sampling_client,
            renderer=RENDERER,
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.5,
            max_tokens=64,
        )

        spans, _ = RENDERER.render_for_completion(
            tinker_messages_to_message_list([{"role": "user", "content": "Hi"}])
        )
        prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
        assert result.prompt_token_ids == prompt.to_ints()
        assert result.completion_token_ids == reply
        assert result.termination.is_stop_sequence
        assert get_text_content(result.parsed_message) == "response"
        call_kwargs = sampling_client.sample.call_args.kwargs
        assert call_kwargs["sampling_params"].temperature == 0.5
        assert call_kwargs["sampling_params"].max_tokens == 64
        assert call_kwargs["sampling_params"].stop == RENDERER.stop()

    @pytest.mark.asyncio
    async def test_with_tools(self) -> None:
        result = await _sample_chat_completion(
            sampling_client=_sampling_client(_sampled_reply("done")),
            renderer=RENDERER,
            messages=[{"role": "user", "content": "Hi"}],
            tools=SEARCH_TOOLS,
        )

        spans, _ = RENDERER.render_for_completion(
            tinker_messages_to_message_list([{"role": "user", "content": "Hi"}])
        )
        prompt_without_tools = tml_tinker.token_spans_to_tinker_model_input(spans)
        assert result.prompt_token_ids != prompt_without_tools.to_ints()
        assert result.termination.is_stop_sequence

    @pytest.mark.asyncio
    async def test_system_prompt_as_content_parts_with_tools(self) -> None:
        """A client may send the system prompt as a list of parts, as smolagents does."""

        async def prompt_token_ids(system: str | list[dict[str, str]]) -> list[int]:
            result = await _sample_chat_completion(
                sampling_client=_sampling_client(_sampled_reply("done")),
                renderer=RENDERER,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Hi"},
                ],
                tools=SEARCH_TOOLS,
            )
            return result.prompt_token_ids

        as_parts = await prompt_token_ids([{"type": "text", "text": "Be helpful."}])

        assert as_parts == await prompt_token_ids("Be helpful.")
        assert "Be helpful." in RENDERER.tokenizer.decode(as_parts)

    @pytest.mark.asyncio
    async def test_custom_stop_sequences(self) -> None:
        # The caller's stop ends the reply, so no end token was sampled.
        reply = _sampled_reply("ok")[:-1]
        sampling_client = _sampling_client(reply)

        result = await _sample_chat_completion(
            sampling_client=sampling_client,
            renderer=RENDERER,
            messages=[{"role": "user", "content": "Hi"}],
            stop=["STOP"],
        )

        call_kwargs = sampling_client.sample.call_args.kwargs
        assert call_kwargs["sampling_params"].stop == ["STOP"]
        assert result.completion_token_ids == reply
        assert result.termination.is_stop_sequence
        assert get_text_content(result.parsed_message) == "ok"

    @pytest.mark.asyncio
    async def test_cut_off_reply_finishes_with_length(self) -> None:
        # No end token: the reply hit max_tokens.
        reply = _sampled_reply("The answer is 4")[:-1]

        result = await _sample_chat_completion(
            sampling_client=_sampling_client(reply),
            renderer=RENDERER,
            messages=[{"role": "user", "content": "Hi"}],
        )

        choice = _sampling_result_to_chat_completion_dict(result)["choices"][0]
        assert choice["finish_reason"] == "length"
        assert choice["message"]["content"] == "The answer is 4"


# ---------------------------------------------------------------------------
# LiteLLM provider
# ---------------------------------------------------------------------------


class TestTinkerLiteLLMProvider:
    def test_register_adds_to_provider_map(self) -> None:
        import litellm

        import tinker_cookbook.third_party.litellm.provider as provider_mod
        from tinker_cookbook.third_party.litellm import register_litellm_provider

        # Reset the singleton so we can test fresh registration
        old_registered = provider_mod._registered_provider
        provider_mod._registered_provider = None

        provider = None
        try:
            original_len = len(litellm.custom_provider_map)
            provider = register_litellm_provider()
            assert len(litellm.custom_provider_map) == original_len + 1
            entry = litellm.custom_provider_map[-1]
            assert entry["provider"] == "tinker"
            assert entry["custom_handler"] is provider

            # Calling again returns the same instance without adding a duplicate
            provider2 = register_litellm_provider()
            assert provider2 is provider
            assert len(litellm.custom_provider_map) == original_len + 1
        finally:
            # Clean up
            if provider is not None:
                litellm.custom_provider_map[:] = [
                    e
                    for e in litellm.custom_provider_map
                    if e.get("custom_handler") is not provider
                ]
            provider_mod._registered_provider = old_registered

    def test_set_client_creates_bundle(self) -> None:
        from tinker_cookbook.third_party.litellm.provider import TinkerLiteLLMProvider

        provider = TinkerLiteLLMProvider()
        mock_client = MagicMock()
        mock_client.get_base_model.return_value = "Qwen/Qwen3-8B"

        with patch("tinker_cookbook.third_party.litellm.provider.get_default_renderer"):
            provider.set_client(mock_client)

        assert "Qwen/Qwen3-8B" in provider._clients
        assert provider._clients["Qwen/Qwen3-8B"].sampling_client is mock_client

    def test_set_client_updates_existing_bundle(self) -> None:
        from tinker_cookbook.third_party.litellm.provider import (
            TinkerLiteLLMProvider,
            _ClientBundle,
        )

        provider = TinkerLiteLLMProvider()
        old_client = MagicMock()
        new_client = MagicMock()
        new_client.get_base_model.return_value = "Qwen/Qwen3-8B"

        provider._clients["Qwen/Qwen3-8B"] = _ClientBundle(
            sampling_client=old_client,
            renderer=MagicMock(),
            base_model="Qwen/Qwen3-8B",
        )

        provider.set_client(new_client)
        assert provider._clients["Qwen/Qwen3-8B"].sampling_client is new_client

    @pytest.mark.asyncio
    async def test_acompletion_requires_base_model(self) -> None:
        from tinker_cookbook.third_party.litellm.provider import TinkerLiteLLMProvider

        provider = TinkerLiteLLMProvider()
        model_response = MagicMock()

        with pytest.raises(ValueError, match="base_model is required"):
            await provider.acompletion(
                model="tinker/test",
                messages=[],
                api_base="",
                custom_prompt_dict={},
                model_response=model_response,
                print_verbose=print,
                encoding=None,
                api_key=None,
                logging_obj=MagicMock(),
                optional_params={},
                litellm_params={},
            )

    @pytest.mark.asyncio
    async def test_acompletion_basic(self) -> None:
        from tinker_cookbook.third_party.litellm.provider import (
            TinkerLiteLLMProvider,
            _ClientBundle,
        )

        provider = TinkerLiteLLMProvider()

        reply = _sampled_reply("Hello!")
        provider._clients["Qwen/Qwen3-8B"] = _ClientBundle(
            sampling_client=_sampling_client(reply),
            renderer=RENDERER,
            base_model="Qwen/Qwen3-8B",
        )

        model_response = MagicMock()

        result = await provider.acompletion(
            model="tinker/my-model",
            messages=[{"role": "user", "content": "Hi"}],
            api_base="",
            custom_prompt_dict={},
            model_response=model_response,
            print_verbose=print,
            encoding=None,
            api_key=None,
            logging_obj=MagicMock(),
            optional_params={"temperature": 0.7, "max_tokens": 64},
            litellm_params={"base_model": "Qwen/Qwen3-8B"},
        )

        assert result is model_response
        # Verify the response was populated
        fields = result.choices[0].message.provider_specific_fields
        assert fields is not None
        spans, _ = RENDERER.render_for_completion(
            tinker_messages_to_message_list([{"role": "user", "content": "Hi"}])
        )
        prompt = tml_tinker.token_spans_to_tinker_model_input(spans)
        assert fields["prompt_token_ids"] == prompt.to_ints()
        assert fields["completion_token_ids"] == reply
