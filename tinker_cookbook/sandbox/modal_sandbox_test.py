import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from tinker_cookbook.exceptions import SandboxError
from tinker_cookbook.sandbox.modal_sandbox import ModalSandboxPool, _cancellation_as_terminated
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError


@_cancellation_as_terminated
async def _cancelled_inside() -> None:
    raise asyncio.CancelledError


def test_inner_cancellation_becomes_sandbox_terminated() -> None:
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(_cancelled_inside())


def test_outer_cancellation_propagates() -> None:
    @_cancellation_as_terminated
    async def slow() -> None:
        await asyncio.sleep(10)

    async def main() -> None:
        task = asyncio.create_task(slow())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


def _pool_with_fake_sandbox(*command_results, write_result=None):
    sandbox = Mock(
        run_command=AsyncMock(side_effect=command_results),
        write_file=AsyncMock(return_value=write_result),
    )
    pool = object.__new__(ModalSandboxPool)
    pool._terminated = False
    pool._warm_pool = asyncio.Queue()
    pool._warm_pool.put_nowait(sandbox)
    pool._active_count = 0
    pool._to_terminate = []
    pool._sandbox_timeout_secs = 10
    return pool, sandbox


@pytest.mark.asyncio
async def test_strict_pool_setup_failure_does_not_grade():
    ok = SandboxResult(stdout="", stderr="", exit_code=0)
    failure = SandboxResult(stdout="", stderr="disk unavailable", exit_code=1)
    pool, sandbox = _pool_with_fake_sandbox(ok, write_result=failure)
    with pytest.raises(SandboxError, match="Failed to write grading file"):
        await pool.run_in_workdir(
            {"run.py": "print(1)"}, ["python", "run.py"], raise_on_sandbox_error=True
        )
    assert sandbox.run_command.await_count == 1  # mkdir only, no grading
    assert pool._active_count == 0
    assert pool._to_terminate == [sandbox]


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox_error", [False, True])
async def test_strict_pool_distinguishes_exit_status_and_operation_failure(sandbox_error):
    ok = SandboxResult(stdout="", stderr="", exit_code=0)
    failure = SandboxResult(
        stdout="", stderr="failed", exit_code=-1, metrics={"sandbox_error": sandbox_error}
    )
    pool, _ = _pool_with_fake_sandbox(ok, failure)
    if sandbox_error:
        with pytest.raises(SandboxError, match="failed"):
            await pool.run_in_workdir({}, ["python", "run.py"], raise_on_sandbox_error=True)
    else:
        # An untagged process exit is still a result, even if its numeric code
        # coincides with the synthetic exit code used for transport errors.
        assert (
            await pool.run_in_workdir({}, ["python", "run.py"], raise_on_sandbox_error=True)
            == failure
        )
