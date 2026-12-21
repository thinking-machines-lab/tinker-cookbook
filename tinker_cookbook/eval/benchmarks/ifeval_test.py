import asyncio

import pytest

from tinker_cookbook.eval.benchmarks.ifeval import IFEvalBenchmarkBuilder, IFEvalMessageEnv


@pytest.mark.parametrize(
    ("response", "strict", "loose"),
    [
        ('"sunrise, goodbye"', 1.0, 1.0),
        ('**"sunrise, goodbye"**', 0.0, 1.0),
        ('Introduction\n"sunrise, goodbye"\nClosing', 0.0, 1.0),
        ('sunrise\n"goodbye"', 0.0, 1.0),
        ('"goodbye"', 0.0, 0.0),
        ("sunrise, goodbye", 0.0, 0.0),
    ],
)
def test_ifeval_loose_accuracy_checks_format_variants(
    response: str, strict: float, loose: float
) -> None:
    env = IFEvalMessageEnv(
        [{"role": "user", "content": "Write a quoted answer that contains sunrise."}],
        ["startend:quotation", "keywords:existence"],
        [{}, {"keywords": ["sunrise"]}],
    )
    result = asyncio.run(env.step({"role": "assistant", "content": response}))
    benchmark_result = IFEvalBenchmarkBuilder().aggregate(
        [result.reward, 0.0], [result.metrics, {}]
    )
    assert result.reward == strict
    assert benchmark_result.score == strict / 2
    assert benchmark_result.metrics["ifeval/loose_accuracy"] == loose / 2


def test_loose_grading_requires_nonempty_response() -> None:
    env = IFEvalMessageEnv(
        [{"role": "user", "content": "Avoid the word sunset."}],
        ["keywords:forbidden_words"],
        [{"forbidden_words": ["sunset"]}],
    )
    result = asyncio.run(env.step({"role": "assistant", "content": " "}))
    assert result.metrics["loose_correct"] == 0.0


def test_ifeval_omits_loose_accuracy_when_resuming_old_trajectory() -> None:
    result = IFEvalBenchmarkBuilder().aggregate([0.0], [{"correct": 0.0, "fraction": 0.5}])
    assert result.score == 0.0
    assert "ifeval/loose_accuracy" not in result.metrics
    assert result.metrics["ifeval/mean_instruction_fraction"] == 0.5
