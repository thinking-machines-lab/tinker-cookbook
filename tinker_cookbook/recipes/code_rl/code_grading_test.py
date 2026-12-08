import asyncio
from typing import Any

import pytest

from tinker_cookbook.recipes.code_rl import code_grading
from tinker_cookbook.sandbox import SandboxBackend
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

_SAMPLE = [{"input": "1 2\n", "output": "3\n", "testtype": "stdin_stdout", "metadata": {}}]


class _RecordingPool:
    def __init__(self, result: SandboxResult) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def run_in_workdir(
        self, files: dict[str, str], command: list[str], timeout: int | None = None
    ) -> SandboxResult:
        self.calls.append({"files": files, "command": command, "timeout": timeout})
        return self.result


def test_boxd_backend_grades_in_the_boxd_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _RecordingPool(SandboxResult(stdout="ok", stderr="", exit_code=0))
    monkeypatch.setattr(code_grading, "_get_boxd_pool", lambda: pool)

    passed, details = asyncio.run(
        code_grading.sandbox_check_correctness(
            _SAMPLE, "print(sum(map(int, input().split())))", backend=SandboxBackend.BOXD
        )
    )

    assert passed is True
    assert details == {"exit_code": 0, "stdout": "ok", "stderr": ""}
    [call] = pool.calls
    assert call["command"] == ["python3", "run.py"]
    assert set(call["files"]) == {"test_cases.txt", "code.py", "testing_util.py", "run.py"}
    assert call["timeout"] == (6 + 1) * 1 + 5


def test_boxd_backend_reports_a_failing_run(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = _RecordingPool(SandboxResult(stdout="", stderr="AssertionError", exit_code=1))
    monkeypatch.setattr(code_grading, "_get_boxd_pool", lambda: pool)

    passed, details = asyncio.run(
        code_grading.sandbox_check_correctness(_SAMPLE, "print(0)", backend=SandboxBackend.BOXD)
    )

    assert passed is False
    assert details["exit_code"] == 1


def test_boxd_pool_skips_setup_when_a_snapshot_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []

    class _Pool:
        def __init__(self, **kwargs: Any) -> None:
            created.append(kwargs)

    import tinker_cookbook.sandbox.boxd_sandbox as boxd_sandbox

    monkeypatch.setattr(boxd_sandbox, "BoxdSandboxPool", _Pool)
    monkeypatch.setattr(code_grading, "_boxd_pool", None)
    monkeypatch.setenv("BOXD_SNAPSHOT", "grader")
    code_grading._get_boxd_pool()
    monkeypatch.setattr(code_grading, "_boxd_pool", None)
    monkeypatch.delenv("BOXD_SNAPSHOT")
    code_grading._get_boxd_pool()

    assert created == [
        {"from_snapshot": "grader", "setup_command": None},
        {"from_snapshot": None, "setup_command": code_grading.BOXD_SETUP_COMMAND},
    ]
