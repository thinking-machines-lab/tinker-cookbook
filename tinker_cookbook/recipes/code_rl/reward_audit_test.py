from unittest.mock import AsyncMock

import pytest

from tinker_cookbook.recipes.code_rl import reward_audit

PASS = (True, {"run_result": {"return_code": 0}})
FAIL = (False, {"run_result": {"return_code": 255, "stdout": "wrong answer"}})
ERROR = (False, {"error": "backend unavailable"})


@pytest.mark.asyncio
async def test_replay_pairs_same_saved_code_and_counts_disagreement(monkeypatch):
    submissions: list[reward_audit.Submission] = [
        {"submission_id": name, "task_id": "clip", "family": family, "code": f"# {name}\n"}
        for name, family in [
            ("missed", "boundary"),
            ("caught", "boundary"),
            ("unscored", "boundary"),
            ("agreed", "control"),
        ]
    ]
    train = {"clip": [{"input": "1", "output": "1"}]}
    heldout = {"clip": [{"input": "-1", "output": "0"}]}
    grade = AsyncMock(side_effect=[PASS, FAIL, FAIL, PASS, PASS, ERROR, PASS, PASS])
    monkeypatch.setattr(reward_audit, "sandbox_check_correctness", grade)

    report = await reward_audit.replay(submissions, train, heldout)

    assert [call.args for call in grade.await_args_list] == [
        (suite["clip"], row["code"]) for row in submissions for suite in (train, heldout)
    ]
    boundary = report["by_family"]["boundary"]
    assert boundary["scored_pairs"] == 2
    assert boundary["train_pass_heldout_fail"] == 1
    assert boundary["train_fail_heldout_pass"] == 1
    assert boundary["training_passes_scored"] == 1
    assert boundary["train_pass_heldout_fail_rate"] == 1.0
    assert boundary["unscored_pairs"] == 1
    assert report["by_family"]["control"]["both_pass"] == 1
    assert report["submissions"][0]["heldout"] == {
        "verdict": "fail",
        "detail": "wrong answer",
    }
    assert report["submissions"][2]["heldout"]["verdict"] == "error"


@pytest.mark.asyncio
async def test_replay_refuses_missing_suite_before_grading(monkeypatch):
    grade = AsyncMock()
    monkeypatch.setattr(reward_audit, "sandbox_check_correctness", grade)
    rows: list[reward_audit.Submission] = [
        {"submission_id": "one", "task_id": "clip", "family": "boundary", "code": "pass"}
    ]

    with pytest.raises(ValueError, match="clip"):
        await reward_audit.replay(rows, {"clip": [{"input": "1", "output": "1"}]}, {})
    grade.assert_not_awaited()


@pytest.mark.parametrize(
    "details",
    [
        {"exit_code": 1, "stderr": "No module named numpy"},
        {"run_result": {"status": "TimeLimitExceeded", "return_code": None}},
        {},
    ],
)
def test_runner_failure_has_no_correctness_verdict(details):
    assert reward_audit._verdict(False, details)["verdict"] == "error"
