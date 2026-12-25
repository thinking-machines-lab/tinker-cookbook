import asyncio
import json
import re
from typing import Annotated

import pytest
from tml_renderers import chat, renderers
from tml_renderers import tinker as tml_tinker
from tml_renderers.renderer import Renderer

from tinker_cookbook.messages import Message, TrainOnWhat, get_text_content
from tinker_cookbook.parsing import decoded_reply, finished_parts, parse_reply, with_end_token
from tinker_cookbook.rl.types import StepResult
from tinker_cookbook.supervised.data import build_supervised_examples
from tinker_cookbook.third_party.tml_renderers_compat import (
    conversation_prefix_with_tools,
    tinker_messages_to_message_list,
)
from tinker_cookbook.tool_use.agent_tool_message_env import build_agent_tool_env
from tinker_cookbook.tool_use.tools import FunctionTool, simple_tool_result, tool
from tinker_cookbook.tool_use.types import ToolResult

USER: Message = {"role": "user", "content": "What is 2+2?"}
REPLY: Message = {
    "role": "assistant",
    "content": [
        {"type": "thinking", "thinking": "Add two and two. " * 20},
        {"type": "text", "text": "4"},
    ],
}

# Qwen and DeepSeek raise on a cut-off reply; Kimi, GLM and Harmony close it with a
# synthetic end. parse_reply must raise for both.
RENDERERS = {
    "Qwen35": renderers.Qwen35(),
    "DeepSeekV41": renderers.DeepSeekV41(),
    "KimiK25": renderers.KimiK25(),
    "Glm53": renderers.Glm53(clear_thinking=False),
    "Nemotron3": renderers.Nemotron3(),
    "GptOss.medium": renderers.GptOss.medium(),
    "Inkling": renderers.Inkling(),
}


def _sampled_reply(renderer: Renderer, reply: Message = REPLY) -> list[int]:
    """The tokens a model samples for REPLY: the trained part of its SFT example."""
    [(model_input, weights)] = build_supervised_examples(
        [USER, reply], renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )
    return [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]


@pytest.mark.parametrize(
    "renderer",
    [pytest.param(r, id=k) for k, r in RENDERERS.items()],
)
def test_finished_reply_parses(renderer: Renderer):
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    message = parse_reply(parser, _sampled_reply(renderer))

    assert message["content"][-1] == {"type": "text", "text": "4"}


def test_empty_finished_reply_is_an_empty_message():
    renderer = RENDERERS["Qwen35"]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))
    reply = _end_token_only(renderer)

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    assert finished_parts(renderer, reply, error.value) == {"role": "assistant", "content": ""}


def test_end_token_inside_open_thinking_has_no_finished_parts():
    # DeepSeek V4.1 reads an end token before </think> as unclosed thinking, not as empty.
    renderer = RENDERERS["DeepSeekV41"]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))
    reply = _end_token_only(renderer)

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    assert finished_parts(renderer, reply, error.value) is None


def _end_token_only(renderer: Renderer) -> list[int]:
    stop = renderer.stop()
    assert isinstance(stop, list) and isinstance(stop[0], int)
    return [stop[0]]


@pytest.mark.parametrize("renderer", list(RENDERERS.values()), ids=list(RENDERERS))
def test_cut_off_reply_raises_and_decodes(renderer: Renderer):
    reply = _sampled_reply(renderer)
    cut_off = reply[: len(reply) // 2]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    with pytest.raises(ValueError) as error:
        parse_reply(parser, cut_off)

    assert finished_parts(renderer, cut_off, error.value) is None
    assert decoded_reply(renderer, cut_off) == {
        "role": "assistant",
        "content": renderer.tokenizer.decode(cut_off),
    }


def _bash(calls: list[str]) -> FunctionTool:
    @tool
    async def bash(command: Annotated[str, "The command to run."]) -> ToolResult:
        """Run a shell command."""
        calls.append(command)
        return simple_tool_result(f"ran: {command}")

    return bash


def _encode(renderer: renderers.Qwen35 | renderers.KimiK25, text: str) -> list[int]:
    """The tokens of ``text``, with each special-token string as its one token."""
    tokenizer = renderer.tokenizer
    ids = [tokenizer.encode_special(name) for name in tokenizer.special_tokens()]
    specials = {tokenizer.decode([i]): i for i in ids}
    pattern = "(" + "|".join(map(re.escape, sorted(specials, key=len, reverse=True))) + ")"
    tokens: list[int] = []
    for piece in re.split(pattern, text):
        tokens += [specials[piece]] if piece in specials else tokenizer.encode_ordinary(piece)
    return tokens


_QWEN_CALL = "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
_QWEN_BROKEN_CALL = (
    "<tool_call>\n<function=bash>\n<parameter=command>\npwd\n</function>\n</tool_call>"
)
_KIMI_CALL = '<|tool_call_begin|>functions.bash:0<|tool_call_argument_begin|>{"command": "ls -la"}<|tool_call_end|>'
_KIMI_BROKEN_CALL = (
    '<|tool_call_begin|>functions.bash:1<|tool_call_argument_begin|>{"command": <|tool_call_end|>'
)

# (renderer, reply text, the text of the unread part). Each reply has one good tool call.
# Text after the tool calls is a part out of order: it is dropped, not unread.
_PARTIAL_REPLIES = {
    "Qwen35-broken_call": (
        renderers.Qwen35(),
        f"I should list.\n</think>\n\n{_QWEN_CALL}\n{_QWEN_BROKEN_CALL}<|im_end|>",
        _QWEN_BROKEN_CALL,
    ),
    "Qwen35-text_after_call": (
        renderers.Qwen35(),
        f"I should list.\n</think>\n\n{_QWEN_CALL}\nDone.<|im_end|>",
        None,
    ),
    "KimiK25-broken_call": (
        renderers.KimiK25(),
        f"I should list.</think><|tool_calls_section_begin|>{_KIMI_CALL}{_KIMI_BROKEN_CALL}"
        "<|tool_calls_section_end|><|im_end|>",
        f"{_KIMI_BROKEN_CALL}<|tool_calls_section_end|>",
    ),
    "KimiK25-text_after_call": (
        renderers.KimiK25(),
        f"I should list.</think><|tool_calls_section_begin|>{_KIMI_CALL}"
        "<|tool_calls_section_end|>Done.<|im_end|>",
        None,
    ),
}


@pytest.mark.parametrize(
    ("renderer", "text", "unread"), list(_PARTIAL_REPLIES.values()), ids=list(_PARTIAL_REPLIES)
)
def test_finished_reply_keeps_the_parts_before_a_content_error(
    renderer: renderers.Qwen35 | renderers.KimiK25, text: str, unread: str | None
):
    prompt = [*conversation_prefix_with_tools([_bash([]).to_spec()]), USER]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list(prompt))

    reply = _encode(renderer, text)
    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    message = finished_parts(renderer, reply, error.value)
    assert message is not None
    [call] = message.get("tool_calls") or []
    assert (call.function.name, json.loads(call.function.arguments)) == (
        "bash",
        {"command": "ls -la"},
    )
    unparsed = [u.raw_text for u in message.get("unparsed_tool_calls") or []]
    assert unparsed == ([] if unread is None else [unread])


def test_env_runs_the_good_call_and_continues():
    renderer, text, _ = _PARTIAL_REPLIES["Qwen35-broken_call"]
    calls: list[str] = []

    async def no_reward(history: list[Message]) -> tuple[float, dict[str, float]]:
        return 0.0, {}

    bash = _bash(calls)
    prompt = [*conversation_prefix_with_tools([bash.to_spec()]), USER]
    env = build_agent_tool_env(renderer, [bash], prompt, no_reward)

    async def run() -> StepResult:
        await env.initial_observation()
        return await env.step(_encode(renderer, text))

    result = asyncio.run(run())

    assert calls == ["ls -la"]
    assert not result.episode_done


def test_second_thinking_part_is_dropped():
    renderer = renderers.Qwen35.disable_thinking()
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))
    reply = _encode(renderer, "Text <think>x</think> more<|im_end|>")

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    message = finished_parts(renderer, reply, error.value)
    assert message is not None
    assert get_text_content(message) == "Text "
    assert not message.get("unparsed_tool_calls")


def test_reply_with_no_cookbook_form_raises_with_no_finished_parts():
    # An Inkling tool call with no tool name has no cookbook message form.
    renderer = renderers.Inkling2()
    model, user = chat.Author(chat.AuthorKind.Model), chat.Author(chat.AuthorKind.User)
    sft = chat.MessageList(
        [
            chat.Message(content=chat.Text("hi"), author=user),
            chat.Message(content=chat.InvokeTool("search weather in SF"), author=model),
            chat.Message(content=chat.ModelEndSampling(), author=model),
        ]
    )
    model_input, weights = tml_tinker.training_example_to_tinker_model_input_and_weights(
        renderer.render_for_sft(sft)[-1]
    )
    reply = [t for t, w in zip(model_input.to_ints(), weights) if w > 0]
    _, parser = renderer.render_for_completion(
        tinker_messages_to_message_list([{"role": "user", "content": "hi"}])
    )

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    assert finished_parts(renderer, reply, error.value) is None


@pytest.mark.parametrize(
    ("renderer", "reply_text"),
    [(renderers.Qwen35.disable_thinking(), "ok"), (renderers.Inkling2RoleColon(), " ok")],
    ids=["end_token", "end_text"],
)
def test_with_end_token_ends_a_reply_once(renderer: Renderer, reply_text: str):
    stop = renderer.stop()
    if isinstance(stop, str):
        end = renderer.tokenizer.encode_ordinary(stop)
    else:
        assert isinstance(stop, list)
        end = [stop[0]]
    reply = renderer.tokenizer.encode_ordinary(reply_text)
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    ended = with_end_token(renderer, reply)

    assert ended == reply + end
    assert with_end_token(renderer, ended) == ended
    parse_reply(parser, ended)


def test_with_end_token_completes_an_inkling_reply():
    renderer = renderers.Inkling2()
    reply = _sampled_reply(renderer, {"role": "assistant", "content": "The answer is 4."})
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    ended = with_end_token(renderer, reply[:-1])

    assert ended == reply
    assert with_end_token(renderer, ended) == ended
    assert parse_reply(parser, ended)["content"] == "The answer is 4."


def test_inkling_reply_cut_off_by_a_caller_stop_keeps_its_text():
    renderer = renderers.Inkling2()
    reply = _sampled_reply(renderer, {"role": "assistant", "content": "The answer is 4."})
    cut = with_end_token(renderer, reply[: len(reply) // 2])
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    with pytest.raises(ValueError) as error:
        parse_reply(parser, cut)

    assert finished_parts(renderer, cut, error.value) is None
    assert "The" in decoded_reply(renderer, cut)["content"]


def test_text_outside_a_channel_is_not_an_empty_reply():
    renderer = RENDERERS["GptOss.medium"]
    stop = renderer.stop()
    assert isinstance(stop, list) and isinstance(stop[0], int)
    reply = renderer.tokenizer.encode_ordinary("Hello") + [stop[0]]
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    assert finished_parts(renderer, reply, error.value) is None


def test_reply_of_only_a_stop_string_is_an_empty_message():
    renderer = renderers.Inkling2RoleColon()
    stop = renderer.stop()
    assert isinstance(stop, str)
    reply = renderer.tokenizer.encode_ordinary(stop)
    _, parser = renderer.render_for_completion(tinker_messages_to_message_list([USER]))

    with pytest.raises(ValueError) as error:
        parse_reply(parser, reply)

    assert finished_parts(renderer, reply, error.value) == {"role": "assistant", "content": ""}
