import asyncio

import pytest

from tinker_cookbook.eval.benchmarks.ifeval import IFEvalMessageEnv


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("", 0.0),
        ("banana", 0.0),
        ("Yes.", 0.0),
        ("My answer is yes", 0.0),
        ("My answer is no!", 0.0),
        ("my answer is yes.", 0.0),
        ("My answer is **yes**.", 0.0),
        ("My answer is perhaps.", 0.0),
        ("My answer is yes.", 1.0),
        ("My answer is no.", 1.0),
        ("My answer is maybe.", 1.0),
        ("After some thought: My answer is no. Here's why.", 1.0),
        ("My answer is yes. My answer is no.", 1.0),
    ],
)
def test_ifeval_constrained_response(response: str, expected: float) -> None:
    env = IFEvalMessageEnv(
        messages=[{"role": "user", "content": "Choose one of the three answers."}],
        instruction_ids=["detectable_format:constrained_response"],
        kwargs_list=[{}],
    )
    result = asyncio.run(env.step({"role": "assistant", "content": response}))
    assert result.reward == expected
    assert result.metrics["fraction"] == expected
