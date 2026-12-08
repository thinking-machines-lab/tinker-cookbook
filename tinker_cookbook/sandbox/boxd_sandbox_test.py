import asyncio
import subprocess
import time
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import boxd
import pytest

from tinker_cookbook.exceptions import SandboxError
from tinker_cookbook.sandbox.boxd_sandbox import (
    BoxdSandbox,
    BoxdSandboxPool,
    capped_command,
    shell_script,
)
from tinker_cookbook.sandbox.sandbox_interface import SandboxTerminatedError

ExecHandler = Callable[[list[str]], boxd.ExecResult]


def _ok(stdout: str = "", stderr: str = "", exit_code: int = 0) -> boxd.ExecResult:
    return boxd.ExecResult(stdout=stdout, stderr=stderr, exit_code=exit_code)


class FakeFiles:
    def __init__(self, machines: "FakeMachines") -> None:
        self._machines = machines
        self.uploads: list[tuple[str, str, str | bytes]] = []
        self.upload_error: BaseException | None = None

    async def upload(
        self, machine_id: str, path: str, data: str | bytes, region: str | None = None
    ) -> int:
        self._machines.regions.append(region)
        if machine_id in self._machines.deleted:
            raise boxd.NotFoundError(f"no machine {machine_id}")
        if self.upload_error is not None:
            raise self.upload_error
        self.uploads.append((machine_id, path, data))
        return len(data)


class FakeMachines:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.deleted: list[str] = []
        self.started: list[str] = []
        self.execs: list[tuple[str, list[str], float | None]] = []
        self.exec_handler: ExecHandler = lambda command: _ok()
        self.create_error: BaseException | None = None
        self.ready_error: BaseException | None = None
        self.status = "running"
        self.regions: list[str | None] = []
        self.files = FakeFiles(self)

    async def create(self, name: str, **kwargs: Any) -> SimpleNamespace:
        if self.create_error is not None:
            raise self.create_error
        machine_id = f"id-{len(self.created)}"
        self.created.append({"name": name, "id": machine_id, **kwargs})
        return SimpleNamespace(id=machine_id, name=name)

    async def wait_until_ready(self, machine_id: str, region: str | None = None) -> None:
        self.regions.append(region)
        if self.ready_error is not None:
            raise self.ready_error

    async def exec(
        self,
        machine_id: str,
        command: list[str],
        timeout: float | None = None,
        region: str | None = None,
    ) -> boxd.ExecResult:
        self.regions.append(region)
        if machine_id in self.deleted:
            raise boxd.NotFoundError(f"no machine {machine_id}")
        self.execs.append((machine_id, command, timeout))
        return self.exec_handler(command)

    async def get(self, machine_id: str, region: str | None = None) -> SimpleNamespace:
        self.regions.append(region)
        return SimpleNamespace(id=machine_id, status=self.status)

    async def start(self, machine_id: str, region: str | None = None) -> None:
        self.regions.append(region)
        self.started.append(machine_id)

    async def delete(self, machine_id: str, region: str | None = None) -> None:
        self.regions.append(region)
        if machine_id in self.deleted:
            raise boxd.NotFoundError(f"no machine {machine_id}")
        self.deleted.append(machine_id)


class FakeClient:
    def __init__(self) -> None:
        self.machines = FakeMachines()
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _client(fake: FakeClient) -> boxd.AsyncBoxd:
    return cast(boxd.AsyncBoxd, fake)


def _script(command: list[str]) -> str:
    """The bash script a sandbox command runs, after the sudo prefix."""
    assert command[:7] == ["sudo", "-n", "-H", "-u", "root", "bash", "-c"]
    return command[7]


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


def test_create_makes_an_isolated_labelled_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BOXD_ORG", "my-org")
    fake = FakeClient()

    sandbox = asyncio.run(
        BoxdSandbox.create(timeout=300, labels={"run": "r1"}, client=_client(fake))
    )

    [created] = fake.machines.created
    assert sandbox.sandbox_id == created["id"]
    assert created["isolated"] is True
    assert created["labels"] == {"run": "r1", "created-by": "tinker-cookbook"}
    assert created["delete_after"] == 300
    assert created["auto_suspend_timeout"] == 0
    assert created["org"] == "my-org"
    assert (created["vcpu"], created["memory"]) == (1, "4G")
    assert created["name"].startswith("tinker-cookbook-")


def test_create_always_sets_isolated_and_the_created_by_label() -> None:
    fake = FakeClient()
    asyncio.run(BoxdSandbox.create(labels={"created-by": "me"}, client=_client(fake)))
    [created] = fake.machines.created
    assert created["isolated"] is True
    assert created["labels"]["created-by"] == "tinker-cookbook"


def test_create_from_snapshot_keeps_the_snapshot_size() -> None:
    fake = FakeClient()
    asyncio.run(BoxdSandbox.create(from_snapshot="grader", client=_client(fake)))
    [created] = fake.machines.created
    assert created["from_snapshot"] == "grader"
    assert (created["vcpu"], created["memory"]) == (None, None)


def test_create_refuses_a_size_with_a_snapshot() -> None:
    fake = FakeClient()
    with pytest.raises(ValueError, match="from_snapshot"):
        asyncio.run(BoxdSandbox.create(from_snapshot="grader", vcpu=2, client=_client(fake)))
    assert fake.machines.created == []


def test_create_with_an_explicit_size_passes_it_through() -> None:
    fake = FakeClient()
    asyncio.run(BoxdSandbox.create(vcpu=4, memory="16G", client=_client(fake)))
    [created] = fake.machines.created
    assert (created["vcpu"], created["memory"]) == (4, "16G")


def test_create_without_timeout_sets_no_delete_timer() -> None:
    fake = FakeClient()
    asyncio.run(BoxdSandbox.create(timeout=None, client=_client(fake)))
    assert fake.machines.created[0]["delete_after"] is None


def test_create_deletes_the_machine_when_setup_fails() -> None:
    fake = FakeClient()
    fake.machines.exec_handler = lambda command: _ok(stderr="no network", exit_code=1)

    with pytest.raises(SandboxError, match="setup command failed"):
        asyncio.run(BoxdSandbox.create(setup_command="pip install x", client=_client(fake)))

    assert fake.machines.deleted == ["id-0"]


def test_create_deletes_the_machine_when_it_never_gets_ready() -> None:
    fake = FakeClient()
    fake.machines.ready_error = TimeoutError("not ready")

    with pytest.raises(TimeoutError):
        asyncio.run(BoxdSandbox.create(client=_client(fake)))

    assert fake.machines.deleted == ["id-0"]


def test_create_passes_its_region_to_every_later_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BOXD_REGION", raising=False)
    fake = FakeClient()

    async def main() -> None:
        sandbox = await BoxdSandbox.create(region="fra", client=_client(fake))
        await sandbox.run_command("true")
        await sandbox.write_file("/x", "y")
        await sandbox.cleanup()

    asyncio.run(main())
    assert fake.machines.created[0]["region"] == "fra"
    assert fake.machines.regions and set(fake.machines.regions) == {"fra"}


def test_create_runs_setup_before_returning() -> None:
    fake = FakeClient()
    asyncio.run(BoxdSandbox.create(setup_command="echo setup", client=_client(fake)))
    [(_, command, _)] = fake.machines.execs
    assert "echo setup" in _script(command)


# ---------------------------------------------------------------------------
# run_command / read_file / write_file
# ---------------------------------------------------------------------------


def _sandbox(fake: FakeClient) -> BoxdSandbox:
    return BoxdSandbox(client=_client(fake), machine_id="m1")


def test_run_command_runs_as_root_in_workdir_and_returns_output() -> None:
    fake = FakeClient()
    fake.machines.exec_handler = lambda command: _ok(stdout="out", stderr="err", exit_code=3)

    result = asyncio.run(_sandbox(fake).run_command("make test", workdir="/app", timeout=12))

    assert (result.stdout, result.stderr, result.exit_code) == ("out", "err", 3)
    [(machine_id, command, timeout)] = fake.machines.execs
    assert machine_id == "m1"
    assert timeout == 12
    script = _script(command)
    assert script.startswith("cd /app || exit 1; ")
    assert "'make test'" in script


def test_run_command_decodes_bytes_output() -> None:
    fake = FakeClient()
    fake.machines.exec_handler = lambda command: boxd.ExecResult(
        stdout=b"caf\xc3\xa9 \xff", stderr=b"", exit_code=0
    )
    result = asyncio.run(_sandbox(fake).run_command("x"))
    assert result.stdout == "café �"


def test_run_command_on_a_deleted_machine_raises_terminated() -> None:
    fake = FakeClient()
    fake.machines.deleted.append("m1")
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(_sandbox(fake).run_command("true"))


def test_run_command_timeout_returns_exit_code_minus_one() -> None:
    fake = FakeClient()

    def timed_out(command: list[str]) -> boxd.ExecResult:
        raise boxd.BoxdError("exec timed out after 5s")

    fake.machines.exec_handler = timed_out
    result = asyncio.run(_sandbox(fake).run_command("sleep 60", timeout=5))
    assert result.exit_code == -1
    assert "timed out" in result.stderr


def test_run_command_starts_a_stopped_machine_and_retries() -> None:
    fake = FakeClient()
    calls = {"n": 0}

    def stopped_once(command: list[str]) -> boxd.ExecResult:
        calls["n"] += 1
        if calls["n"] == 1:
            raise boxd.ConflictError("machine is stopped")
        return _ok(stdout="ran")

    fake.machines.exec_handler = stopped_once
    fake.machines.status = "stopped"
    result = asyncio.run(_sandbox(fake).run_command("echo ran"))
    assert result.stdout == "ran"
    assert fake.machines.started == ["m1"]


def test_run_command_does_not_restart_a_running_machine_on_conflict() -> None:
    fake = FakeClient()

    def conflict(command: list[str]) -> boxd.ExecResult:
        raise boxd.ConflictError("state changed")

    fake.machines.exec_handler = conflict
    result = asyncio.run(_sandbox(fake).run_command("echo once"))
    assert result.exit_code == -1
    assert fake.machines.started == []
    assert len(fake.machines.execs) == 1  # the command was not sent a second time


def test_heartbeat_on_a_deleted_machine_raises_terminated() -> None:
    fake = FakeClient()
    fake.machines.deleted.append("m1")
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(_sandbox(fake).send_heartbeat())


def test_read_file_with_max_bytes_reads_only_that_much() -> None:
    fake = FakeClient()
    asyncio.run(_sandbox(fake).read_file("/a b.txt", max_bytes=10))
    [(_, command, _)] = fake.machines.execs
    assert "head -c 10" in _script(command)


def test_write_file_uploads_then_moves_into_place_as_root() -> None:
    fake = FakeClient()

    result = asyncio.run(
        _sandbox(fake).write_file("/app/tests/run.sh", b"#!/bin/sh\n", executable=True)
    )

    assert result.exit_code == 0
    [(machine_id, staging, data)] = fake.machines.files.uploads
    assert machine_id == "m1"
    assert staging.startswith("/tmp/")
    assert data == b"#!/bin/sh\n"
    [(_, command, _)] = fake.machines.execs
    script = _script(command)
    assert "mkdir -p /app/tests" in script
    assert "chmod +x /app/tests/run.sh" in script
    assert staging in script


def test_write_file_filesystem_error_is_a_failed_result_not_a_dead_machine() -> None:
    fake = FakeClient()
    fake.machines.files.upload_error = boxd.MachineFileNotFoundError(
        "no such directory", reason="not_found"
    )
    result = asyncio.run(_sandbox(fake).write_file("/x", "y"))
    assert result.exit_code == -1
    assert "no such directory" in result.stderr


def test_write_file_on_a_deleted_machine_raises_terminated() -> None:
    fake = FakeClient()
    fake.machines.deleted.append("m1")
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(_sandbox(fake).write_file("/x", "y"))


def test_cleanup_deletes_once_and_is_safe_to_repeat() -> None:
    fake = FakeClient()
    sandbox = _sandbox(fake)
    asyncio.run(sandbox.cleanup())
    asyncio.run(sandbox.cleanup())
    assert fake.machines.deleted == ["m1"]
    assert fake.closed is False  # the caller owns this client


def test_commands_after_cleanup_raise_terminated_without_calling_boxd() -> None:
    fake = FakeClient()
    sandbox = _sandbox(fake)
    asyncio.run(sandbox.cleanup())
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(sandbox.run_command("true"))
    with pytest.raises(SandboxTerminatedError):
        asyncio.run(sandbox.write_file("/x", "y"))
    assert fake.machines.execs == []


def test_cleanup_closes_an_owned_client_once() -> None:
    fake = FakeClient()
    sandbox = BoxdSandbox(client=_client(fake), machine_id="m1", owns_client=True)
    asyncio.run(sandbox.cleanup())
    asyncio.run(sandbox.cleanup())
    assert fake.closed is True
    assert fake.machines.deleted == ["m1"]


# ---------------------------------------------------------------------------
# capped_command runs in real bash
# ---------------------------------------------------------------------------


def _bash(script: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["bash", "-c", script], capture_output=True, timeout=30)


def test_capped_command_keeps_exit_code_and_streams() -> None:
    proc = _bash(capped_command("echo out; echo err >&2; exit 7", 1000))
    assert proc.returncode == 7
    assert proc.stdout == b"out\n"
    assert proc.stderr == b"err\n"


def test_capped_command_cuts_each_stream_without_breaking_the_command(tmp_path: Any) -> None:
    marker = tmp_path / "finished"
    command = f"head -c 1000000 /dev/zero; head -c 1000000 /dev/zero >&2; touch {marker}; exit 4"
    proc = _bash(capped_command(command, 100))
    assert proc.returncode == 4
    assert len(proc.stdout) == 100
    assert len(proc.stderr) == 100
    assert marker.exists()  # the command ran to the end after its output was capped


def test_capped_command_returns_while_a_background_process_runs() -> None:
    start = time.monotonic()
    proc = _bash(capped_command("nohup sleep 20 > /dev/null 2>&1 & echo started", 1000))
    assert proc.returncode == 0
    assert proc.stdout == b"started\n"
    assert time.monotonic() - start < 10
    subprocess.run(["pkill", "-f", "^sleep 20$"], check=False)


def test_capped_command_reports_a_failure_from_the_command() -> None:
    proc = _bash(capped_command("false", 1000))
    assert proc.returncode == 1


def test_shell_script_runs_in_the_workdir() -> None:
    proc = _bash(shell_script("pwd; exit 3", "/", 1000))
    assert proc.returncode == 3
    assert proc.stdout == b"/\n"


def test_shell_script_fails_when_the_workdir_is_missing() -> None:
    proc = _bash(shell_script("echo ran; exit 0", "/does/not/exist", 1000))
    assert proc.returncode == 1
    assert proc.stdout == b""
    assert b"/does/not/exist" in proc.stderr


def test_capped_command_quotes_the_command() -> None:
    proc = _bash(capped_command("printf '%s' \"a'b\"", 1000))
    assert proc.stdout == b"a'b"


# ---------------------------------------------------------------------------
# BoxdSandboxPool
# ---------------------------------------------------------------------------


def test_pool_uses_each_sandbox_once_and_deletes_it() -> None:
    fake = FakeClient()
    fake.machines.exec_handler = lambda command: _ok(stdout="passed")

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=2, client=_client(fake))
        first = await pool.run_in_workdir({"code.py": "print(1)"}, ["python3", "code.py"])
        second = await pool.run_in_workdir({"code.py": "print(2)"}, ["python3", "code.py"])
        assert first.stdout == second.stdout == "passed"
        await pool.terminate()

    asyncio.run(main())

    used = {machine_id for machine_id, _, _ in fake.machines.execs}
    assert len(used) == 2  # one machine per request
    assert sorted(fake.machines.deleted) == sorted(m["id"] for m in fake.machines.created)
    assert all(m["isolated"] for m in fake.machines.created)


def test_pool_writes_files_into_a_fresh_workdir() -> None:
    fake = FakeClient()

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=1, client=_client(fake))
        await pool.run_in_workdir({"a.py": "x", "b.txt": "y"}, ["python3", "a.py"], timeout=9)
        await pool.terminate()

    asyncio.run(main())

    staged = [data for _, _, data in fake.machines.files.uploads]
    assert sorted(staged) == ["x", "y"]
    *_, (_, last_command, last_timeout) = fake.machines.execs
    assert last_timeout == 9
    assert _script(last_command).startswith("cd /workspace/")
    assert "'python3 a.py'" in _script(last_command)


def test_pool_fails_fast_when_the_api_key_is_refused() -> None:
    fake = FakeClient()
    fake.machines.create_error = boxd.AuthenticationError("invalid api key")

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=1, client=_client(fake))
        with pytest.raises(SandboxError, match="invalid api key"):
            await asyncio.wait_for(pool.run_in_workdir({}, ["true"]), timeout=10)
        await pool.terminate()

    asyncio.run(main())


@pytest.mark.parametrize(
    "error",
    [boxd.NotFoundError("no snapshot named grader"), ValueError("bad size")],
)
def test_pool_fails_fast_on_errors_retrying_cannot_fix(error: BaseException) -> None:
    fake = FakeClient()
    fake.machines.create_error = error

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=1, client=_client(fake))
        with pytest.raises(SandboxError, match="cannot create sandboxes"):
            await asyncio.wait_for(pool.run_in_workdir({}, ["true"]), timeout=10)
        await pool.terminate()

    asyncio.run(main())


def test_pool_gives_up_after_repeated_create_failures() -> None:
    fake = FakeClient()
    fake.machines.create_error = boxd.RateLimitError("machine limit reached")

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=2, max_create_failures=3, client=_client(fake))
        with pytest.raises(SandboxError, match="machine limit reached"):
            await asyncio.wait_for(pool.run_in_workdir({}, ["true"]), timeout=15)
        await pool.terminate()

    asyncio.run(main())


def test_pool_terminate_deletes_warm_sandboxes_and_closes_nothing_it_does_not_own() -> None:
    fake = FakeClient()

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=3, client=_client(fake))
        for _ in range(50):
            if len(fake.machines.created) == 3:
                break
            await asyncio.sleep(0.05)
        await pool.terminate()

    asyncio.run(main())

    assert len(fake.machines.created) == 3
    assert sorted(fake.machines.deleted) == sorted(m["id"] for m in fake.machines.created)
    assert fake.closed is False


def test_pool_after_terminate_refuses_work() -> None:
    fake = FakeClient()

    async def main() -> None:
        pool = BoxdSandboxPool(pool_size=1, client=_client(fake))
        await pool.terminate()
        with pytest.raises(SandboxError, match="terminated"):
            await pool.run_in_workdir({}, ["true"])

    asyncio.run(main())
