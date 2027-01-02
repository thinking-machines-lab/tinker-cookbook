"""Tests for ProblemEnv format-reward semantics.

A reply is well-formed only when the model sampled its end token. A reply cut off
before it (e.g. by max_tokens) earns no format reward, but its decoded text still earns
answer credit.
"""

from __future__ import annotations

import asyncio

import pytest
from tml_renderers import renderers

from tinker_cookbook.messages import Message
from tinker_cookbook.parsing_test import _sampled_reply
from tinker_cookbook.rl.problem_env import ProblemEnv

_QUESTION = "What is 2 + 2?"
_ANSWER: Message = {"role": "assistant", "content": "The answer is 4."}


class _StubProblem(ProblemEnv):
    def get_question(self) -> str:
        return _QUESTION

    def check_answer(self, sample_str: str) -> bool:
        return "4" in sample_str

    def check_format(self, sample_str: str) -> bool:
        return sample_str.strip() != ""

    def get_reference_answer(self) -> str:
        return "4"


def _score(tokens: list[int]):
    env = _StubProblem(renderers.Qwen35(), format_coef=0.1)

    async def run():
        await env.initial_observation()
        return await env.step(tokens)

    return asyncio.run(run())


def test_finished_reply_earns_format_and_answer():
    result = _score(_sampled_reply(renderers.Qwen35(), _ANSWER))

    assert result.metrics["format"] == 1.0
    assert result.metrics["correct"] == 1.0
    assert result.reward == pytest.approx(1.0)


def test_reply_without_its_end_token_keeps_answer_credit():
    tokens = _sampled_reply(renderers.Qwen35(), _ANSWER)

    result = _score(tokens[:-1])

    assert result.metrics["format"] == 0.0
    assert result.metrics["correct"] == 1.0
    # reward = 0.1 * (0 - 1) + 1.0
    assert result.reward == pytest.approx(0.9)
