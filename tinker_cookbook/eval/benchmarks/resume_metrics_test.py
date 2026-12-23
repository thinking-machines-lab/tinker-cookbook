"""Benchmark summaries retain rollout counters across samples and resumes."""

import asyncio
from collections.abc import Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
import tinker
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture

from tinker_cookbook.completers import StopCondition
from tinker_cookbook.eval.benchmarks import (
    REGISTRY,
    load_result,
    load_summary,
    load_trajectories,
    run_benchmark,
    run_benchmarks,
)
from tinker_cookbook.eval.benchmarks._types import (
    METRIC_MAX_TOKENS_REACHED,
    BenchmarkBuilder,
    BenchmarkConfig,
    BenchmarkResult,
    ExampleId,
    Logs,
)
from tinker_cookbook.renderers.base import Renderer
from tinker_cookbook.rl.types import Action, ActionExtra, Env, Observation, StepResult
from tinker_cookbook.stores.eval_store import EvalStore

Mode = Literal["success", "truncated", "custom", "error"]


class _Tokenizer:
    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(token) for token in tokens)


class _Renderer:
    tokenizer = _Tokenizer()


class _Sampler:
    def __init__(self, mode: Mode):
        self.mode = mode
        self.calls = 0

    def sample(
        self,
        prompt: tinker.ModelInput,
        num_samples: int = 1,
        sampling_params: tinker.SamplingParams | None = None,
    ) -> AwaitableConcurrentFuture[tinker.types.SampleResponse]:
        self.calls += 1
        if self.mode == "error" and prompt.to_ints()[-1] == 1:
            raise ValueError("Synthetic sampling failure")
        future: Future[tinker.types.SampleResponse] = Future()
        future.set_result(
            tinker.types.SampleResponse(
                sequences=[
                    tinker.types.SampledSequence(
                        tokens_np=np.array([20, 21], dtype=np.int32),
                        logprobs_np=np.array([-1.0, -1.0], dtype=np.float32),
                        stop_reason="stop",
                        sequence_id=f"synthetic-{self.calls}-{index}",
                    )
                    for index in range(num_samples)
                ]
            )
        )
        return AwaitableConcurrentFuture(future)


class _CounterEnv(Env):
    def __init__(self, index: int, mode: Mode):
        self.example_id: ExampleId | None = f"counter-{index}"
        self.index = index
        self.mode = mode

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        return tinker.ModelInput.from_ints([10, 11, self.index]), []

    async def step(self, action: Action, *, extra: ActionExtra | None = None) -> StepResult:
        metrics = {"correct": float(self.mode != "truncated")}
        if self.mode == "truncated":
            metrics[METRIC_MAX_TOKENS_REACHED] = 1.0
        return StepResult(
            reward=metrics["correct"],
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=[],
            metrics=metrics,
            logs={"fixture": "counter"},
        )


class _CounterBenchmark(BenchmarkBuilder):
    name = "resume_counters"

    def __init__(self, mode: Mode):
        self.mode: Mode = mode

    def make_envs(self, renderer: Renderer, config: BenchmarkConfig) -> Sequence[Env]:
        count = min(config.max_examples or 2, 2)
        return [_CounterEnv(index, self.mode) for index in range(count)]


def _custom_grade(response: str, logs: Logs) -> float:
    assert response == "20 21" and logs["fixture"] == "counter"
    return 0.5


def _run_saved_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark: BenchmarkBuilder,
    sampler: _Sampler,
    num_samples: int,
) -> BenchmarkResult:
    monkeypatch.setitem(REGISTRY, benchmark.name, benchmark)
    results = asyncio.run(
        run_benchmarks(
            [benchmark.name],
            cast(tinker.SamplingClient, sampler),
            cast(Renderer, _Renderer()),
            BenchmarkConfig(num_samples=num_samples, save_dir=str(tmp_path)),
        )
    )
    result = results[benchmark.name]
    assert load_result(str(tmp_path), benchmark.name) == result

    # Re-saving through EvalStore must preserve the runner's coverage, even without a score.
    store = EvalStore(tmp_path / "store")
    store.write_summary("test", results)
    expected = load_summary(str(tmp_path))[benchmark.name]
    assert store.read_summary("test") == {
        benchmark.name: {**expected, "num_errors": result.num_errors}
    }
    return result


def test_pass_at_k_coverage_follows_ids_across_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rounds = iter([[0, 1], [1, 0], [1]])

    class ShuffledBenchmark(_CounterBenchmark):
        def make_envs(self, renderer: Renderer, config: BenchmarkConfig) -> Sequence[Env]:
            return [_CounterEnv(index, self.mode) for index in next(rounds)]

    # Example 0 succeeds twice. Example 1 fails three times, so only it qualifies for k=3.
    benchmark = ShuffledBenchmark("error")
    result = _run_saved_benchmark(tmp_path, monkeypatch, benchmark, _Sampler("error"), 3)
    assert result.num_errors == 3
    assert result.pass_at_k == {1: 0.5, 3: 0.0}
    assert result.metrics["pass@1/num_eligible"] == 2
    assert result.metrics["pass@1/num_skipped"] == 0
    assert result.metrics["pass@3/num_eligible"] == 1
    assert result.metrics["pass@3/num_skipped"] == 1
    summary = load_summary(str(tmp_path))[benchmark.name]
    assert summary["pass_at_k"] == {"1": 0.5, "3": 0.0}
    assert summary["pass_at_k_coverage"] == {
        "1": {"num_eligible": 2, "num_skipped": 0},
        "3": {"num_eligible": 1, "num_skipped": 1},
    }


class _IdBenchmark(BenchmarkBuilder):
    name = "example_ids"

    def __init__(self, *rounds: Sequence[tuple[ExampleId | None, Mode]]):
        self.rounds = iter(rounds)

    def make_envs(self, renderer: Renderer, config: BenchmarkConfig) -> Sequence[Env]:
        envs = []
        for index, (eid, mode) in enumerate(next(self.rounds)):
            env = _CounterEnv(index, mode)
            env.example_id = eid
            envs.append(env)
        return envs


@pytest.mark.parametrize("number", [0, 1])
def test_numeric_and_text_ids_do_not_create_a_spurious_pass_at_two(
    number: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _IdBenchmark([(number, "success")], [(str(number), "truncated")])
    _run_saved_benchmark(tmp_path, monkeypatch, benchmark, _Sampler("success"), 2)
    summary = load_summary(str(tmp_path))[benchmark.name]
    assert summary["pass_at_k"] == {"1": 0.5}
    assert summary["pass_at_k_coverage"]["2"] == {"num_eligible": 0, "num_skipped": 2}
    assert "pass_at_k_unmatched_attempts" not in summary


def _run_single(tmp_path: Path, benchmark: BenchmarkBuilder, sampler: _Sampler) -> BenchmarkResult:
    return asyncio.run(
        run_benchmark(
            benchmark,
            cast(tinker.SamplingClient, sampler),
            cast(Renderer, _Renderer()),
            BenchmarkConfig(save_dir=str(tmp_path), concurrency=1),
        )
    )


def test_numeric_ids_survive_storage_and_resume(tmp_path: Path) -> None:
    benchmark = _IdBenchmark(
        [(0, "success"), ("0", "truncated"), (101, "success")],
        [(101, "success"), ("0", "truncated"), (0, "success")],
    )
    sampler = _Sampler("success")
    for _ in range(2):
        assert _run_single(tmp_path, benchmark, sampler).score == 2 / 3
    assert sampler.calls == 3
    assert {row.example_id for row in load_trajectories(str(tmp_path), benchmark.name)} == {
        0,
        "0",
        101,
    }


@pytest.mark.parametrize("eid", [None, "", "same"])
def test_pass_at_k_warns_once_and_reports_unmatched_attempts(
    eid: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The first two rows swap places. Matching by order would turn 50% into 100%.
    benchmark = _IdBenchmark(
        [(eid, "success"), (eid, "truncated"), ("1", "truncated")],
        [(eid, "truncated"), (eid, "success"), ("1", "truncated")],
    )
    sampler = _Sampler("success")
    result = _run_saved_benchmark(tmp_path, monkeypatch, benchmark, sampler, 2)
    assert sampler.calls == 6
    assert result.score == 2 / 6
    assert result.pass_at_k == {1: 0.0, 2: 0.0}
    assert result.metrics["pass@2/num_eligible"] == 1
    assert result.metrics["pass_at_k_unmatched_attempts"] == 4
    assert load_summary(str(tmp_path))[benchmark.name]["pass_at_k_unmatched_attempts"] == 4
    warnings = [r for r in caplog.records if "example_id" in r.message]
    assert len(warnings) == 1
    assert warnings[0].levelname == "WARNING"


def test_late_duplicate_invalidates_earlier_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _IdBenchmark(
        [("a", "success")], [("a", "success")], [("a", "success"), ("a", "truncated")]
    )
    result = _run_saved_benchmark(tmp_path, monkeypatch, benchmark, _Sampler("success"), 3)
    assert result.pass_at_k == {}
    assert result.score == 0.75
    summary = load_summary(str(tmp_path))[benchmark.name]
    assert "pass_at_k" not in summary
    assert summary["pass_at_k_unmatched_attempts"] == 4


@pytest.mark.parametrize(
    ("cached", "current_id", "new_calls"),
    [
        ([("", "success")], "", 0),
        ([("", "truncated")], "0", 1),
        ([("0", "truncated")], "", 1),
        ([("a", "success"), ("a", "truncated")], "a", 1),
    ],
)
def test_resume_distinguishes_positions_and_cached_duplicates(
    tmp_path: Path, cached: list[tuple[ExampleId, Mode]], current_id: str, new_calls: int
) -> None:
    benchmark = _IdBenchmark(cached, [(current_id, "success")])
    sampler = _Sampler("success")

    _run_single(tmp_path, benchmark, sampler)
    assert _run_single(tmp_path, benchmark, sampler).score == 1.0
    assert sampler.calls == len(cached) + new_calls
    row = load_trajectories(str(tmp_path), benchmark.name)[-1]
    assert row.example_id == (current_id or "0")
    assert row.example_id_is_positional == (current_id == "")


def test_resume_never_reuses_one_reward_for_two_rows(tmp_path: Path) -> None:
    sampler = _Sampler("success")
    for _ in range(2):
        benchmark = _IdBenchmark([("a", "success"), ("a", "truncated")])
        assert _run_single(tmp_path, benchmark, sampler).score == 0.5
    assert sampler.calls == 4


def test_legacy_row_index_is_not_reused_as_a_real_id(tmp_path: Path) -> None:
    benchmark = _IdBenchmark([("0", "success")], [("0", "success")])
    directory = tmp_path / benchmark.name
    directory.mkdir()
    # Older runs wrote "0" for both a missing ID at row zero and a literal ID of "0".
    (directory / "trajectories.jsonl").write_text('{"idx": 0, "example_id": "0", "reward": 0}\n')
    sampler = _Sampler("success")
    for _ in range(2):
        assert _run_single(tmp_path, benchmark, sampler).score == 1.0
    assert sampler.calls == 1


@pytest.mark.parametrize("cached_examples", [1, 2])
@pytest.mark.parametrize("mode", ["success", "truncated", "custom", "error"])
def test_resume_preserves_rollout_summary(tmp_path: Path, cached_examples: int, mode: Mode) -> None:
    renderer = cast(Renderer, _Renderer())
    benchmark = _CounterBenchmark(mode)
    sampler = _Sampler(mode)
    fresh_sampler = _Sampler(mode)
    grade_fn = _custom_grade if mode == "custom" else None
    cached_path = str(tmp_path / "resumed")

    async def run() -> tuple[BenchmarkResult, BenchmarkResult]:
        await run_benchmark(
            benchmark,
            cast(tinker.SamplingClient, sampler),
            renderer,
            BenchmarkConfig(save_dir=cached_path, max_examples=cached_examples, grade_fn=grade_fn),
        )
        assert sampler.calls == cached_examples
        resumed = await run_benchmark(
            benchmark,
            cast(tinker.SamplingClient, sampler),
            renderer,
            BenchmarkConfig(save_dir=cached_path, grade_fn=grade_fn),
        )
        fresh = await run_benchmark(
            benchmark,
            cast(tinker.SamplingClient, fresh_sampler),
            renderer,
            BenchmarkConfig(save_dir=str(tmp_path / "fresh"), grade_fn=grade_fn),
        )
        return resumed, fresh

    resumed, fresh = asyncio.run(run())
    assert sampler.calls == fresh_sampler.calls == 2
    successful = 1 if mode == "error" else 2
    assert fresh.num_errors == int(mode == "error")
    assert fresh.num_truncated == (2 if mode == "truncated" else 0)
    assert fresh.score == (0.0 if mode == "truncated" else successful / 2)
    assert fresh.metrics == {
        "total_ac_tokens": 2 * successful,
        "total_ob_tokens": 3 * successful,
        "total_turns": successful,
        "turns_per_episode": successful / 2,
        "ac_tokens_per_turn": 2.0,
        "ob_tokens_per_turn": 3.0,
    }
    assert resumed.metrics == fresh.metrics
    assert resumed.score == fresh.score
    assert resumed.num_errors == fresh.num_errors
    assert resumed.num_truncated == fresh.num_truncated
    for row in load_trajectories(cached_path, benchmark.name):
        if row.error is not None:
            continue
        assert row.metrics["_eval_turns"] == 1
        assert row.metrics["_eval_ac_tokens"] == 2
        assert row.metrics["_eval_ob_tokens"] == 3
        if mode == "custom":
            assert row.metrics["custom_graded"] == 1.0
            assert row.reward == 0.5
