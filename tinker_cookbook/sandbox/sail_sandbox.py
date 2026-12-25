"""
Thin wrapper around Sail's Sailbox API.

Sail provides cloud-based sandboxed execution environments called Sailboxes.
Requires a Sail API key: `export SAIL_API_KEY=...`

Configuration via environment variables:
    SAIL_POOL_SIZE: Number of sandboxes in the pool (default: 32)
    SAIL_CREATION_RATE_LIMIT: Max sandboxes created per second (default: 4)

See: https://docs.sailresearch.com/sailbox-sdk
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import functools
import logging
import os
import shlex
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from typing import Any, TypeVar, cast

try:
    import sail
except ImportError:
    raise ImportError(
        "sail is required for SailSandbox. "
        "Install it with: uv pip install 'tinker-cookbook[sail] @ "
        "git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'"
    ) from None

from tinker_cookbook.exceptions import SandboxError
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Coroutine[Any, Any, SandboxResult]])


async def _read_stream_capped(stream: AsyncIterator[bytes], max_bytes: int) -> str:
    """Read a Sail stream up to *max_bytes*, draining the rest so the command is not paused."""
    chunks: list[bytes] = []
    remaining = max_bytes
    async for chunk in stream:
        if remaining > 0:
            chunks.append(chunk[:remaining])
            remaining -= len(chunks[-1])
    return b"".join(chunks).decode("utf-8", errors="replace")


def _sail_errors_as_results(fn: _F) -> _F:
    """Turn Sail errors into ``SandboxTerminatedError`` or a failed ``SandboxResult``.

    A Sailbox that is gone, or whose host was lost, raises ``SandboxTerminatedError``. Any
    other Sail error, or a timeout, becomes a ``SandboxResult`` with exit code -1.
    """

    @functools.wraps(fn)
    async def wrapped(*args: Any, **kwargs: Any) -> SandboxResult:
        try:
            return await fn(*args, **kwargs)
        except (sail.SailboxTerminatedError, sail.SailboxHostLostError) as e:
            raise SandboxTerminatedError(str(e)) from e
        except (sail.SailError, TimeoutError) as e:
            return SandboxResult(stdout="", stderr=f"{type(e).__name__}: {e}", exit_code=-1)

    return cast(_F, wrapped)


class SailSandbox:
    """
    Persistent Sail sandbox for code execution. Conforms to SandboxInterface.

    Usage:
        sandbox = await SailSandbox.create()

        await sandbox.write_file("/workspace/code.py", "print('hello')")
        result = await sandbox.run_command("python3 /workspace/code.py")
        print(result.stdout)

        await sandbox.cleanup()
    """

    def __init__(self, sailbox: sail.Sailbox, max_stream_output_bytes: int = 128 * 1024) -> None:
        self._sailbox = sailbox
        self._max_stream_output_bytes = max_stream_output_bytes

    @classmethod
    async def create(
        cls,
        app_name: str = "tinker-cookbook-runner",
        image: sail.ImageDefinition | None = None,
        image_build_timeout: int = 1800,
        vcpu_count: int = 1,
        memory_limit_gib: int | None = None,
        disk_limit_gib: int | None = None,
        egress_policy: sail.EgressPolicy | Mapping[str, Any] | str | None = None,
        max_lifetime_seconds: int | None = None,
        terminate_after_idle_seconds: int | None = None,
        max_stream_output_bytes: int = 128 * 1024,
    ) -> SailSandbox:
        """Create a new Sailbox.

        Args:
            app_name: Sail app that owns the Sailbox; created on first use.
            image: Image to boot. Defaults to Sail's Debian base image.
            image_build_timeout: Seconds allowed to pull or build the image.
            vcpu_count: Virtual CPUs.
            memory_limit_gib: Memory limit in GiB. Sail rounds it up to a size it supports,
                at least 16. None uses Sail's default.
            disk_limit_gib: Disk limit in GiB, at least 8. Sail rounds it up to a size it
                supports. None uses Sail's default.
            egress_policy: Outbound network policy, such as sail.EgressPolicy.no_network().
                None leaves outbound access unrestricted.
            max_lifetime_seconds: Seconds after which Sail terminates the Sailbox, even
                mid-command. None lets it live until cleanup().
            terminate_after_idle_seconds: Seconds without activity, at least 60, after which
                Sail terminates the Sailbox. A running command is activity. None sets no
                idle limit.
            max_stream_output_bytes: Default cap on stdout and stderr returned by run_command.
        """
        app = await sail.App.find.aio(app_name, mint_if_missing=True)
        sailbox = await sail.Sailbox.create.aio(
            app=app,
            image=image,
            image_build_timeout=image_build_timeout,
            name=f"tinker-cookbook-{uuid.uuid4().hex[:12]}",
            vcpu_count=vcpu_count,
            memory_limit_gib=memory_limit_gib,
            disk_limit_gib=disk_limit_gib,
            egress_policy=egress_policy,
            max_lifetime_seconds=max_lifetime_seconds,
            terminate_after_idle_seconds=terminate_after_idle_seconds,
        )
        return cls(sailbox, max_stream_output_bytes=max_stream_output_bytes)

    @property
    def sandbox_id(self) -> str:
        return self._sailbox.sailbox_id

    @property
    def sailbox(self) -> sail.Sailbox:
        """The SDK handle, for Sail features that SandboxInterface does not cover."""
        return self._sailbox

    async def send_heartbeat(self, timeout: int = 30) -> None:
        """No-op. An idle Sailbox does not time out; it sleeps until the next operation."""

    @_sail_errors_as_results
    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        """Run a shell command in the sandbox.

        The command runs under ``bash -lc`` as root, whatever ``USER`` the image sets.
        *workdir* must already exist. A command killed for exceeding *timeout* reports
        ``metrics={"timed_out": True}``.
        """
        cap = max_output_bytes if max_output_bytes is not None else self._max_stream_output_bytes
        async with await self._sailbox.exec.aio(
            ["bash", "-lc", command], cwd=workdir, timeout=timeout, user="0:0"
        ) as proc:
            stdout, stderr, result = await asyncio.gather(
                _read_stream_capped(proc.stdout_bytes, cap),
                _read_stream_capped(proc.stderr_bytes, cap),
                proc.wait(),
            )
        return SandboxResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=result.exit_code,
            metrics={"timed_out": True} if result.timed_out else {},
        )

    @_sail_errors_as_results
    async def read_file(
        self, path: str, max_bytes: int | None = None, timeout: int = 60
    ) -> SandboxResult:
        """Read a file from the sandbox."""
        chunks: list[bytes] = []
        remaining = max_bytes
        async with asyncio.timeout(timeout), self._sailbox.fs.read_stream(path) as stream:
            async for chunk in stream:
                if remaining is not None:
                    chunk = chunk[:remaining]
                    remaining -= len(chunk)
                chunks.append(chunk)
                if remaining == 0:
                    break
        content = b"".join(chunks).decode("utf-8", errors="replace")
        return SandboxResult(stdout=content, stderr="", exit_code=0)

    @_sail_errors_as_results
    async def write_file(
        self,
        path: str,
        content: str | bytes = "",
        executable: bool = False,
        timeout: int = 60,
    ) -> SandboxResult:
        """Write content to a file in the sandbox, creating parent directories as needed."""
        async with asyncio.timeout(timeout):
            await self._sailbox.fs.write.aio(path, content, mode=0o755 if executable else 0o644)
        return SandboxResult(stdout="", stderr="", exit_code=0)

    @_sail_errors_as_results
    async def write_files(
        self, files: Mapping[str, str | bytes], timeout: int = 60
    ) -> SandboxResult:
        """Write several files in one call, creating parent directories as needed."""
        async with asyncio.timeout(timeout):
            await self._sailbox.fs.write_files.aio(files)
        return SandboxResult(stdout="", stderr="", exit_code=0)

    async def cleanup(self) -> None:
        """Terminate the Sailbox. Safe to call more than once."""
        await self._sailbox.terminate.aio()


class SailSandboxPool:
    """
    Pool of Sail sandboxes for concurrent execution.

    Each sandbox handles one request at a time. The pool manages
    borrowing and returning sandboxes automatically.

    Sail terminates a pooled sandbox that sits idle for ``terminate_after_idle_seconds``,
    so a job that is killed leaves none behind.

    Configuration via environment variables:
        SAIL_POOL_SIZE: Number of sandboxes in the pool (default: 32)
        SAIL_CREATION_RATE_LIMIT: Max sandboxes created per second (default: 4)
    """

    def __init__(
        self,
        *,
        pool_size: int | None = None,  # Number of warm sandboxes to maintain during the job run.
        sandbox_timeout_secs: int = 1200,  # Default timeout for a run_in_workdir command.
        image: sail.ImageDefinition | None = None,
        app_name: str = "tinker-cookbook-runner",
        # Idle seconds after which Sail terminates a sandbox. None sets no idle limit.
        terminate_after_idle_seconds: int | None = 3600,
    ):
        self._pool_size = pool_size or int(os.getenv("SAIL_POOL_SIZE", "32"))
        self._creation_rate_limit = int(os.getenv("SAIL_CREATION_RATE_LIMIT", "4"))
        self._sandbox_timeout_secs = sandbox_timeout_secs
        self._image = image
        self._app_name = app_name
        self._terminate_after_idle_seconds = terminate_after_idle_seconds
        self._terminated = False

        self._warm_pool: asyncio.Queue[SailSandbox] = asyncio.Queue()  # Warm pool of sandboxes.
        self._to_terminate: list[SailSandbox] = []  # Sandboxes pending termination.
        self._active_count = 0  # Number of in-use sandboxes.
        self._sandboxes: set[SailSandbox] = set()  # Every sandbox created and not yet terminated.
        # The creation failure that a retry cannot fix; once set, the pool creates nothing more.
        self._creation_error: sail.SailError | None = None

        self._maintainer = asyncio.create_task(self._maintain_pool())
        # Pooled Sailboxes have no lifetime cap, so terminate any left when Python exits.
        atexit.register(self._terminate_at_exit)

    async def _create(self) -> SailSandbox:
        return await SailSandbox.create(
            app_name=self._app_name,
            image=self._image,
            terminate_after_idle_seconds=self._terminate_after_idle_seconds,
        )

    async def _maintain_pool(self) -> None:
        """Background task to handle all sandbox creation and termination."""
        while not self._terminated:
            try:
                await self._maintain_pool_step()
            except Exception as e:
                logger.error(f"Error maintaining SailSandboxPool: {e}")
            await asyncio.sleep(1.0)

    async def _maintain_pool_step(self) -> None:
        """Terminate used sandboxes, then top up the pool unless creation cannot succeed."""
        # Batch terminate used sandboxes
        if self._to_terminate:
            to_terminate, self._to_terminate = self._to_terminate, []
            await self._cleanup(to_terminate)

        if self._creation_error is not None:
            return

        # Create new sandboxes in parallel (respecting rate limit)
        total = self._warm_pool.qsize() + self._active_count
        need = min(self._creation_rate_limit, self._pool_size - total)
        if need > 0:
            await asyncio.gather(*(self._add_sandbox() for _ in range(need)))

    async def _add_sandbox(self) -> None:
        """Create one sandbox and add it to the warm pool."""
        try:
            sandbox = await self._create()
        except Exception as e:
            logger.error(f"Error creating Sail sandbox: {e}")
            if isinstance(e, sail.SailError) and not e.retryable:
                self._creation_error = e
            return
        self._sandboxes.add(sandbox)
        await self._warm_pool.put(sandbox)

    async def _cleanup(self, sandboxes: list[SailSandbox]) -> None:
        """Terminate sandboxes, requeuing any whose termination fails with a retryable error."""
        results = await asyncio.gather(*(sb.cleanup() for sb in sandboxes), return_exceptions=True)
        for sandbox, result in zip(sandboxes, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(f"Error terminating Sail sandbox {sandbox.sandbox_id}: {result}")
                if isinstance(result, sail.SailError) and result.retryable:
                    self._to_terminate.append(sandbox)
                    continue
            self._sandboxes.discard(sandbox)

    async def _acquire(self) -> SailSandbox:
        """Wait for a warm sandbox and mark it active, raising if the pool can provide none."""
        while True:
            if self._terminated:
                raise SandboxError("SailSandboxPool has been terminated.")
            if self._creation_error is not None and self._warm_pool.empty():
                raise SandboxError(
                    f"SailSandboxPool cannot create sandboxes: {self._creation_error}"
                ) from self._creation_error
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(1.0):
                    sandbox = await self._warm_pool.get()
                if self._terminated:
                    # terminate() collects it from the warm pool.
                    self._warm_pool.put_nowait(sandbox)
                    continue
                # No other task runs between taking the sandbox and counting it, so
                # terminate() always sees it as warm or active.
                self._active_count += 1
                return sandbox

    def _release(self, sandbox: SailSandbox) -> None:
        """Return a used sandbox to the maintainer for termination."""
        self._active_count -= 1
        self._to_terminate.append(sandbox)

    async def run_in_workdir(
        self,
        files: Mapping[str, str | bytes],
        command: list[str],
        timeout: int | None = None,
    ) -> SandboxResult:
        """
        Execute command with files using an available sandbox from the pool.
        If all sandboxes are busy, waits until one becomes available.

        Creates an isolated workdir, writes files, and runs the command. A sandbox that
        Sail terminated while it waited in the pool is replaced by another.

        Args:
            files: Files to write {filename: content}
            command: Command and arguments (e.g., ["python", "run.py"])
            timeout: Execution timeout in seconds

        Raises:
            SandboxError: If the pool is terminated, or has no sandbox left after Sail
                rejected creation with an error a retry cannot fix, such as a bad API key.
        """
        replaced = 0
        while True:
            sandbox = await self._acquire()
            try:
                workdir = f"/workspace/{uuid.uuid4().hex[:12]}"
                try:
                    if files:
                        # Writing the files also creates the workdir.
                        result = await sandbox.write_files(
                            {
                                f"{workdir}/{filename}": content
                                for filename, content in files.items()
                            }
                        )
                    else:
                        result = await sandbox.run_command(
                            f"mkdir -p {shlex.quote(workdir)}", timeout=timeout or 60
                        )
                except SandboxTerminatedError:
                    # Sail terminates a sandbox that waited past its idle limit. At most
                    # pool_size sandboxes were waiting, so one more has another cause.
                    if replaced == self._pool_size:
                        raise
                    replaced += 1
                    continue
                if result.exit_code != 0:
                    return result
                return await sandbox.run_command(
                    shlex.join(command),
                    workdir=workdir,
                    timeout=timeout or self._sandbox_timeout_secs,
                )
            finally:
                self._release(sandbox)

    async def terminate(self) -> None:
        """Exit the pool and terminate all sandboxes."""
        self._terminated = True

        # Let an in-flight maintenance step finish so the sandboxes it is
        # creating land in the warm pool and get terminated below.
        await self._maintainer

        # Wait for active sandboxes to finish and be added to _to_terminate
        while self._active_count > 0:
            await asyncio.sleep(0.5)

        # Collect and terminate all sandboxes
        all_sandboxes, self._to_terminate = self._to_terminate, []
        while not self._warm_pool.empty():
            try:
                all_sandboxes.append(self._warm_pool.get_nowait())
            except asyncio.QueueEmpty:
                break
        await self._cleanup(all_sandboxes)
        # A sandbox whose termination failed with a retryable error is left for the exit hook.
        if not self._sandboxes:
            atexit.unregister(self._terminate_at_exit)

    def _terminate_at_exit(self) -> None:
        """Terminate the sandboxes still alive, using the synchronous SDK calls."""
        self._terminated = True
        sandboxes, self._sandboxes = self._sandboxes, set()
        for sandbox in sandboxes:
            try:
                sandbox.sailbox.terminate()
            except sail.SailError as e:
                logger.error(f"Error terminating Sail sandbox {sandbox.sandbox_id}: {e}")
