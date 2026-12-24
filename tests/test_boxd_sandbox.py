"""Smoke tests for BoxdSandbox and BoxdSandboxPool.

Require a boxd API key and network access; skipped when BOXD_API_KEY is not set.
Each test deletes the machines it creates.

Optional environment variables:
    BOXD_ORG, BOXD_REGION: Org and region for the test machines.
    BOXD_TEST_NAME_PREFIX: Machine name prefix (default: tinker-cookbook-test).
    BOXD_TEST_LABELS: Extra machine labels, e.g. "team=rl,owner=me".
    BOXD_TEST_LIFETIME: Machine lifetime in seconds (default: 600; 0 for none).
    BOXD_TEST_SNAPSHOT: A snapshot with numpy installed, for the from_snapshot test.
"""

import asyncio
import hashlib
import os
import time

import pytest
import pytest_asyncio

boxd = pytest.importorskip("boxd")

from tinker_cookbook.exceptions import SandboxError  # noqa: E402
from tinker_cookbook.recipes.code_rl import code_grading  # noqa: E402
from tinker_cookbook.sandbox import SandboxBackend  # noqa: E402
from tinker_cookbook.sandbox.boxd_sandbox import BoxdSandbox, BoxdSandboxPool  # noqa: E402
from tinker_cookbook.sandbox.sandbox_interface import SandboxTerminatedError  # noqa: E402

requires_boxd = pytest.mark.skipif(
    not os.environ.get("BOXD_API_KEY"), reason="BOXD_API_KEY not set"
)

_NAME_PREFIX = os.environ.get("BOXD_TEST_NAME_PREFIX", "tinker-cookbook-test")
_LABELS = dict(
    item.split("=", 1) for item in os.environ.get("BOXD_TEST_LABELS", "").split(",") if item
)
_LIFETIME = int(os.environ.get("BOXD_TEST_LIFETIME", "600")) or None


async def _create(**kwargs) -> BoxdSandbox:
    return await BoxdSandbox.create(
        timeout=_LIFETIME, name_prefix=_NAME_PREFIX, labels=_LABELS, **kwargs
    )


def _pool(**kwargs) -> BoxdSandboxPool:
    return BoxdSandboxPool(
        sandbox_timeout_secs=_LIFETIME, name_prefix=_NAME_PREFIX, labels=_LABELS, **kwargs
    )


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def sandbox():
    """Shared boxd sandbox for the tests that only read and write files."""
    sb = await _create()
    yield sb
    await sb.cleanup()


pytestmark = [requires_boxd, pytest.mark.asyncio(loop_scope="module")]


@pytest.mark.timeout(60)
async def test_run_command_streams_exit_code_and_workdir(sandbox):
    result = await sandbox.run_command("echo out; echo err >&2; exit 3")
    assert (result.stdout, result.stderr, result.exit_code) == ("out\n", "err\n", 3)

    result = await sandbox.run_command("whoami; pwd", workdir="/root")
    assert result.stdout == "root\n/root\n"


@pytest.mark.timeout(60)
async def test_write_and_read_file_as_root(sandbox):
    content = "#!/bin/bash\necho hello world\n"
    result = await sandbox.write_file("/app/tests/test.sh", content, executable=True)
    assert result.exit_code == 0, result.stderr

    read = await sandbox.read_file("/app/tests/test.sh")
    assert read.stdout == content
    run = await sandbox.run_command("/app/tests/test.sh")
    assert run.stdout == "hello world\n"
    head = await sandbox.read_file("/app/tests/test.sh", max_bytes=11)
    assert head.stdout == "#!/bin/bash"


@pytest.mark.timeout(120)
async def test_write_file_binary_round_trip(sandbox):
    data = os.urandom(5 * 1024 * 1024)
    result = await sandbox.write_file("/workspace/blob.bin", data)
    assert result.exit_code == 0, result.stderr

    digest = await sandbox.run_command("sha256sum /workspace/blob.bin")
    assert digest.stdout.split()[0] == hashlib.sha256(data).hexdigest()


@pytest.mark.timeout(60)
async def test_output_is_capped(sandbox):
    result = await sandbox.run_command(
        "head -c 1000000 /dev/zero | tr '\\0' a; exit 5", max_output_bytes=1000
    )
    assert result.exit_code == 5
    assert result.stdout == "a" * 1000


@pytest.mark.timeout(60)
async def test_timeout_kills_the_command(sandbox):
    start = time.monotonic()
    result = await sandbox.run_command("sleep 120; echo late", timeout=3)
    assert result.exit_code == -1
    assert time.monotonic() - start < 20

    left = await sandbox.run_command("pgrep -fx 'sleep 120' || echo none")
    assert left.stdout.strip() == "none"


@pytest.mark.timeout(60)
async def test_background_process_survives_between_calls(sandbox):
    await sandbox.run_command("nohup sleep 300 > /dev/null 2>&1 &")
    await sandbox.send_heartbeat()
    result = await sandbox.run_command("pgrep -fx 'sleep 300' > /dev/null && echo alive")
    assert result.stdout == "alive\n"


@pytest.mark.timeout(60)
async def test_machine_is_isolated_and_labelled(sandbox):
    async with boxd.AsyncBoxd() as client:
        machine = await client.machines.get(sandbox.sandbox_id)
    assert machine.networking.isolated is True
    assert machine.labels["created-by"] == "tinker-cookbook"
    assert machine.idle.suspend_after in (0, None)


@pytest.mark.timeout(180)
async def test_stopped_machine_is_started_again():
    sb = await _create()
    try:
        async with boxd.AsyncBoxd() as client:
            await client.machines.stop(sb.sandbox_id)
        result = await sb.run_command("echo back")
        assert result.stdout == "back\n"
    finally:
        await sb.cleanup()


@pytest.mark.timeout(120)
async def test_cleanup_deletes_the_machine():
    sb = await _create()
    await sb.cleanup()
    await sb.cleanup()  # a second cleanup is a no-op

    with pytest.raises(SandboxTerminatedError):
        await sb.run_command("true")
    async with boxd.AsyncBoxd() as client:
        with pytest.raises(boxd.NotFoundError):
            await client.machines.get(sb.sandbox_id)


@pytest.mark.timeout(120)
async def test_setup_command_runs_before_create_returns():
    sb = await _create(setup_command="uv pip install --system --break-system-packages -q numpy")
    try:
        result = await sb.run_command("python3 -c 'import numpy; print(numpy.__name__)'")
        assert result.stdout == "numpy\n"
    finally:
        await sb.cleanup()


@pytest.mark.timeout(120)
@pytest.mark.skipif(not os.environ.get("BOXD_TEST_SNAPSHOT"), reason="BOXD_TEST_SNAPSHOT not set")
async def test_create_from_snapshot_keeps_its_packages():
    sb = await _create(from_snapshot=os.environ["BOXD_TEST_SNAPSHOT"])
    try:
        result = await sb.run_command("python3 -c 'import numpy; print(numpy.__name__)'")
        assert result.stdout == "numpy\n"
    finally:
        await sb.cleanup()


@pytest.mark.timeout(180)
async def test_pool_runs_each_request_on_a_fresh_machine():
    pool = _pool(pool_size=2)
    try:
        first, second = await asyncio.gather(
            pool.run_in_workdir(
                {"run.py": "import socket; print(socket.gethostname())"}, ["python3", "run.py"]
            ),
            pool.run_in_workdir(
                {"run.py": "import socket; print(socket.gethostname())"}, ["python3", "run.py"]
            ),
        )
        assert first.exit_code == second.exit_code == 0
        assert first.stdout != second.stdout
    finally:
        await pool.terminate()


@pytest.mark.timeout(60)
async def test_pool_with_a_wrong_api_key_fails_fast():
    pool = BoxdSandboxPool(pool_size=1, client=boxd.AsyncBoxd(api_key="not-a-real-key"))
    try:
        with pytest.raises(SandboxError):
            await pool.run_in_workdir({}, ["true"])
    finally:
        await pool.terminate()


@pytest.mark.timeout(300)
async def test_code_rl_grading_on_boxd(monkeypatch):
    sample = [
        {"input": "1 2\n", "output": "3\n", "testtype": "stdin_stdout", "metadata": {}},
        {"input": "5 7\n", "output": "12\n", "testtype": "stdin_stdout", "metadata": {}},
    ]
    pool = _pool(pool_size=2, setup_command=code_grading.BOXD_SETUP_COMMAND)
    monkeypatch.setattr(code_grading, "_boxd_pool", pool)
    try:
        passed, _ = await code_grading.sandbox_check_correctness(
            sample, "a, b = map(int, input().split())\nprint(a + b)", backend=SandboxBackend.BOXD
        )
        failed, _ = await code_grading.sandbox_check_correctness(
            sample, "print(0)", backend=SandboxBackend.BOXD
        )
        assert passed is True
        assert failed is False
    finally:
        await pool.terminate()
