"""Replay saved code against training and independently authored held-out tests.

The submissions JSONL contains submission_id, task_id, family, and code (the
already extracted Python source). Both suite files map task IDs to nonempty
lists of LiveCodeBench test cases, as passed to sandbox_check_correctness.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from tinker_cookbook.recipes.code_rl import code_grading
from tinker_cookbook.recipes.code_rl.code_grading import sandbox_check_correctness

TestSuites = dict[str, list[dict[str, Any]]]


class Submission(TypedDict):
    submission_id: str
    task_id: str
    family: str
    code: str


class Grade(TypedDict):
    verdict: Literal["pass", "fail", "error"]
    detail: NotRequired[str]


def _verdict(passed: bool, details: dict[str, Any]) -> Grade:
    if passed:
        return {"verdict": "pass"}

    run = details.get("run_result") or details
    # The existing LiveCodeBench judge uses sys.exit(-1) for a rejected
    # submission. Other failures (for example, a sandbox timeout) lack a verdict.
    if "error" not in details and run.get("return_code", run.get("exit_code")) == 255:
        return {"verdict": "fail", "detail": str(run.get("stdout", "")).strip()}
    return {
        "verdict": "error",
        "detail": str(
            details.get("error")
            or run.get("stderr")
            or details.get("message")
            or run.get("status")
            or "verifier did not return a verdict"
        ),
    }


def _summarize(counts: Counter[tuple[str, str]]) -> dict[str, int | float | None]:
    both_pass = counts["pass", "pass"]
    both_fail = counts["fail", "fail"]
    train_only = counts["pass", "fail"]
    heldout_only = counts["fail", "pass"]
    scored = both_pass + both_fail + train_only + heldout_only
    train_passes = both_pass + train_only

    return {
        "scored_pairs": scored,
        "unscored_pairs": sum(counts.values()) - scored,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "train_pass_heldout_fail": train_only,
        "train_fail_heldout_pass": heldout_only,
        "training_passes_scored": train_passes,
        "train_pass_heldout_fail_rate": train_only / train_passes if train_passes else None,
    }


async def replay(
    submissions: list[Submission],
    train: TestSuites,
    heldout: TestSuites,
) -> dict[str, Any]:
    """Score the same source with both suites and report agreement by family."""
    ids: set[str] = set()
    for row in submissions:
        task = row["task_id"]
        if not train.get(task) or not heldout.get(task):
            raise ValueError(f"Task {task!r} needs both training and held-out tests.")
        submission_id = row["submission_id"]
        if submission_id in ids:
            raise ValueError(f"Duplicate submission ID {submission_id!r}.")
        ids.add(submission_id)

    rows = []
    total: Counter[tuple[str, str]] = Counter()
    by_family: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
    for row in submissions:
        task, code = row["task_id"], row["code"]
        train_grade = _verdict(*(await sandbox_check_correctness(train[task], code)))
        heldout_grade = _verdict(*(await sandbox_check_correctness(heldout[task], code)))
        pair = train_grade["verdict"], heldout_grade["verdict"]
        total[pair] += 1
        by_family[row["family"]][pair] += 1
        rows.append(
            {
                "submission_id": row["submission_id"],
                "task_id": task,
                "family": row["family"],
                "source_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "training": train_grade,
                "heldout": heldout_grade,
            }
        )

    return {
        "overall": _summarize(total),
        "by_family": {family: _summarize(counts) for family, counts in sorted(by_family.items())},
        "submissions": rows,
    }


async def _run(args: argparse.Namespace) -> None:
    submissions = [
        json.loads(line)
        for line in args.submissions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train = json.loads(args.training.read_text(encoding="utf-8"))
    heldout = json.loads(args.heldout.read_text(encoding="utf-8"))
    try:
        report = await replay(submissions, train, heldout)
    finally:
        await code_grading._get_sandboxfusion_client().close()
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submissions", type=Path, help="Saved submissions JSONL")
    parser.add_argument("training", type=Path, help="Original training test suites JSON")
    parser.add_argument("heldout", type=Path, help="Independently authored test suites JSON")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
