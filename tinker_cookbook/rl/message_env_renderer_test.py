"""EnvFromMessageEnv with a real renderer."""

import asyncio

import pytest
from tml_renderers import renderers

from tinker_cookbook.messages import Message
from tinker_cookbook.rl.message_env import (
    EnvFromMessageEnv,
    MessageEnv,
    MessageStepResult,
    _render_prompt,
)

USER: Message = {"role": "user", "content": "Count to 3."}


class _CountingEnv(MessageEnv):
    """Asks for a second count that stops before "3"."""

    def __init__(self) -> None:
        self.replies: list[Message] = []

    async def initial_observation(self) -> list[Message]:
        return [USER]

    async def step(self, message: Message) -> MessageStepResult:
        self.replies.append(message)
        if len(self.replies) == 2:
            return MessageStepResult(reward=1.0, episode_done=True, next_messages=[])
        return MessageStepResult(
            reward=0.0,
            episode_done=False,
            next_messages=[USER, message, {"role": "user", "content": "Again."}],
            next_stop_condition=["3"],
        )


class _ThreeTurnCustomStopEnv(MessageEnv):
    """Continues for a third turn after turn 2 stops on a custom stop condition."""

    def __init__(self) -> None:
        self.replies: list[Message] = []

    async def initial_observation(self) -> list[Message]:
        return [USER]

    async def step(self, message: Message) -> MessageStepResult:
        self.replies.append(message)
        if len(self.replies) == 1:
            return MessageStepResult(
                reward=0.0,
                episode_done=False,
                next_messages=[USER, message, {"role": "user", "content": "Again."}],
                next_stop_condition=["3"],
            )
        if len(self.replies) == 2:
            return MessageStepResult(
                reward=0.0,
                episode_done=False,
                next_messages=[
                    USER,
                    self.replies[0],
                    {"role": "user", "content": "Again."},
                    message,
                    {"role": "user", "content": "Finish."},
                ],
            )
        return MessageStepResult(reward=1.0, episode_done=True, next_messages=[])


def test_reply_ended_by_the_env_stop_parses():
    renderer = renderers.Qwen35.disable_thinking()
    stop = renderer.stop()
    assert isinstance(stop, list)
    end = stop[0]
    assert isinstance(end, int)
    message_env = _CountingEnv()
    env = EnvFromMessageEnv(renderer, message_env)

    async def run() -> float:
        await env.initial_observation()
        await env.step([*renderer.tokenizer.encode_ordinary("1, 2, 3"), end])
        # The sampler stopped on "3", so the reply has no end token.
        result = await env.step(renderer.tokenizer.encode_ordinary("1, 2, "))
        return result.reward

    assert asyncio.run(run()) == 1.0
    assert message_env.replies[-1] == {"role": "assistant", "content": "1, 2, "}


@pytest.mark.parametrize(
    "renderer",
    [renderers.Qwen35.disable_thinking(), renderers.Qwen3.disable_thinking()],
    ids=["qwen35", "qwen3"],
)
def test_custom_stop_turn_preserves_closing_token_in_next_observation(renderer):
    stop = renderer.stop()
    assert isinstance(stop, list)
    end = stop[0]
    assert isinstance(end, int)
    message_env = _ThreeTurnCustomStopEnv()
    env = EnvFromMessageEnv(renderer, message_env)

    async def run():
        await env.initial_observation()
        await env.step([*renderer.tokenizer.encode_ordinary("1, 2, 3"), end])
        # Turn 2 stopped on custom stop "3" (no end token), and turn 3 continues.
        turn2_result = await env.step(renderer.tokenizer.encode_ordinary("1, 2, "))
        turn3_result = await env.step([*renderer.tokenizer.encode_ordinary("done"), end])
        return turn2_result, turn3_result

    turn2_result, turn3_result = asyncio.run(run())
    assert turn3_result.reward == 1.0

    expected_messages: list[Message] = [
        USER,
        {"role": "assistant", "content": "1, 2, 3"},
        {"role": "user", "content": "Again."},
        {"role": "assistant", "content": "1, 2, "},
        {"role": "user", "content": "Finish."},
    ]
    expected_ob, _ = _render_prompt(renderer, expected_messages)
    assert turn2_result.next_observation.to_ints() == expected_ob.to_ints()
