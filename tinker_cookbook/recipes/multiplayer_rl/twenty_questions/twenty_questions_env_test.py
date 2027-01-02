import asyncio

import pytest
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook.completers import MessageCompleter
from tinker_cookbook.messages import Message, TrainOnWhat
from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.recipes.multiplayer_rl.twenty_questions.env import (
    TwentyQuestionsEnv,
    _answerer_renderer,
)
from tinker_cookbook.supervised.data import build_supervised_examples
from tinker_cookbook.third_party.tml_renderers_compat import tinker_messages_to_message_list


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("Qwen/Qwen3.5-9B", renderers.Qwen35.disable_thinking()),
        ("Qwen/Qwen3.6-35B-A3B", renderers.Qwen36.disable_thinking()),
        ("Qwen/Qwen3.8-27B", renderers.Qwen38.disable_thinking()),
        ("Qwen/Qwen3-8B", renderers.Qwen3.disable_thinking()),
        ("moonshotai/Kimi-K2.5", get_default_renderer("moonshotai/Kimi-K2.5")),
    ],
)
def test_answerer_renderer_turns_thinking_off_for_qwen(model: str, expected: Renderer):
    assert _answerer_renderer(model) == expected


class _RenderingAnswerer(MessageCompleter):
    def __init__(self) -> None:
        self.seen: list[list[Message]] = []

    async def __call__(self, messages: list[Message]) -> Message:
        self.seen.append(messages)
        tinker_messages_to_message_list(messages)  # the answerer renders what it gets
        return {"role": "assistant", "content": "no"}


def test_answerer_gets_the_question_text_when_the_player_thinks():
    asyncio.run(_play_one_thinking_turn())


async def _play_one_thinking_turn():
    player_renderer = renderers.Qwen35()
    answerer = _RenderingAnswerer()
    env = TwentyQuestionsEnv(answerer=answerer, answer="dog", renderer=player_renderer)
    await env.initial_observation()
    reply: Message = {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Start with a broad question."},
            {"type": "text", "text": "Is it an animal?"},
        ],
    }
    model_input, weights = build_supervised_examples(
        [env.sys_for_player, reply], player_renderer, TrainOnWhat.LAST_ASSISTANT_MESSAGE
    )[-1]
    action = [t for t, w in zip(model_input.to_ints(), weights.tolist()) if w > 0]

    await env.step(action)

    assert answerer.seen[0][-1] == {"role": "user", "content": "Is it an animal?"}


class _ThinkingAnswerer(MessageCompleter):
    async def __call__(self, messages: list[Message]) -> Message:
        return {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "The secret word is dog."},
                {"type": "text", "text": "no"},
            ],
        }


def test_player_gets_the_answer_text_when_the_answerer_thinks():
    asyncio.run(_answer_one_turn_with_thinking())


async def _answer_one_turn_with_thinking():
    renderer = renderers.Qwen35.disable_thinking()
    env = TwentyQuestionsEnv(answerer=_ThinkingAnswerer(), answer="dog", renderer=renderer)
    await env.initial_observation()
    stop = renderer.stop()
    assert isinstance(stop, list)
    end = stop[0]
    assert isinstance(end, int)
    action = [*renderer.tokenizer.encode_ordinary("Is it a cat?"), end]

    await env.step(action)

    assert env._convo_for_player()[-1] == {"role": "user", "content": "no"}
