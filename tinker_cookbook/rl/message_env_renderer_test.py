"""EnvFromMessageEnv with a real renderer."""

import asyncio

from tml_renderers import renderers

from tinker_cookbook.messages import Message
from tinker_cookbook.rl.message_env import EnvFromMessageEnv, MessageEnv, MessageStepResult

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
