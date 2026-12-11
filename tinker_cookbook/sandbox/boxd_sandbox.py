"""
Thin wrapper around boxd machines.

boxd (https://boxd.sh?ref=tinker-cookbook) runs each sandbox as a cloud VM with Ubuntu 24.04
and Python 3. Every machine created here is isolated: it is on no private network with your
other machines and has no boxd credentials inside. It does have outbound internet access.

Requires a boxd API key: create one with `boxd auth keys create <name>` and export it as
BOXD_API_KEY.

Configuration via environment variables:
    BOXD_API_KEY: API key (required)
    BOXD_ORG: Org to create machines in (default: the org of the API key)
    BOXD_REGION: Region to create machines in, e.g. "fra" or "nyc" (default: the account's)
    BOXD_POOL_SIZE: Number of machines in the pool (default: 32)
    BOXD_CREATION_RATE_LIMIT: Max machine creations the pool starts per second (default: 4)

See: https://docs.boxd.sh/reference/python-sdk?ref=tinker-cookbook
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import shlex
import time
import uuid
from collections.abc import Mapping

try:
    import boxd
except ImportError:
    raise ImportError(
        "boxd is required for BoxdSandbox. "
        "Install it with: uv pip install 'tinker-cookbook[boxd] @ "
        "git+https://github.com/thinking-machines-lab/tinker-cookbook.git@nightly'"
    ) from None

from tinker_cookbook.exceptions import SandboxError
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult, SandboxTerminatedError
from tinker_cookbook.utils.misc_utils import safezip

logger = logging.getLogger(__name__)

DEFAULT_MAX_OUTPUT_BYTES = 128 * 1024
DEFAULT_VCPU = 1
DEFAULT_MEMORY = "4G"
CREATED_BY_LABEL = {"created-by": "tinker-cookbook"}

# Errors from creating a machine that retrying cannot fix: a refused key, a missing
# snapshot, an invalid size or name.
_FATAL_CREATE_ERRORS: tuple[type[BaseException], ...] = (
    boxd.AuthenticationError,
    boxd.PermissionDeniedError,
    boxd.NotFoundError,
    ValueError,
)


def capped_command(command: str, max_output_bytes: int) -> str:
    """Wrap a shell command so stdout and stderr are each cut at ``max_output_bytes``.

    The command runs in ``bash -lc``. Output past the cap is read and dropped, so the
    command never sees a closed pipe, and the wrapper exits with the command's exit code.
    Only plain pipes are used, so a process the command starts in the background with its
    output redirected does not hold the call open.
    """
    cap = int(max_output_bytes)
    drain = f"{{ head -c {cap}; cat > /dev/null; }}"
    return (
        "set -o pipefail; "
        f"{{ bash -lc {shlex.quote(command)} 2>&1 1>&3 3>&- | {drain} 1>&2; }} 3>&1 | {drain}"
    )


def shell_script(command: str, workdir: str | None, max_output_bytes: int) -> str:
    """The script ``run_command`` runs: change to ``workdir``, then the capped command.

    A ``workdir`` that does not exist fails the command with exit code 1.
    """
    script = capped_command(command, max_output_bytes)
    if workdir is not None:
        script = f"cd {shlex.quote(workdir)} || exit 1; {script}"
    return script


def _as_text(data: str | bytes) -> str:
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


class BoxdSandbox:
    """
    A boxd machine used as a sandbox. Conforms to SandboxInterface.

    Commands run as ``user`` (default ``root``, like a container) in a fresh ``bash -lc``.
    The machine is deleted by ``cleanup()``, or by boxd once ``timeout`` seconds have passed.

    Usage:
        sandbox = await BoxdSandbox.create()

        await sandbox.write_file("/workspace/code.py", "print('hello')")
        result = await sandbox.run_command("python3 /workspace/code.py")
        print(result.stdout)

        await sandbox.cleanup()
    """

    def __init__(
        self,
        client: boxd.AsyncBoxd,
        machine_id: str,
        user: str = "root",
        max_stream_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        region: str | None = None,
        owns_client: bool = False,
    ) -> None:
        self._client = client
        self._machine_id = machine_id
        self._user = user
        self._max_stream_output_bytes = max_stream_output_bytes
        self._region = region
        self._owns_client = owns_client
        self._deleted = False

    @classmethod
    async def create(
        cls,
        timeout: int | None = 600,
        *,
        vcpu: int | None = None,
        memory: int | str | None = None,
        from_snapshot: str | None = None,
        setup_command: str | None = None,
        name_prefix: str = "tinker-cookbook",
        labels: Mapping[str, str] | None = None,
        org: str | None = None,
        region: str | None = None,
        user: str = "root",
        max_stream_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        client: boxd.AsyncBoxd | None = None,
    ) -> BoxdSandbox:
        """Create an isolated boxd machine and wait until it runs commands.

        Args:
            timeout: Lifetime of the machine in seconds. boxd deletes it after this time
                even if ``cleanup()`` never runs. None keeps it until ``cleanup()``.
            vcpu: Number of vCPUs (1, 2, 4 or 8). A new machine gets 1 vCPU and 4 GB
                when neither ``vcpu`` nor ``memory`` is given.
            memory: Memory, e.g. "4G". Must match ``vcpu`` (1/4G, 2/8G, 4/16G, 8/32G).
                A machine started from a snapshot keeps the snapshot's size, so ``vcpu``
                and ``memory`` cannot be combined with ``from_snapshot``.
            from_snapshot: Name of a boxd snapshot to start from, e.g. one with your
                dependencies installed. None starts from the default Ubuntu image.
            setup_command: Shell command run once as ``user`` before the sandbox is
                returned, e.g. to install packages. A non-zero exit fails the create.
            name_prefix: Machine names are ``<name_prefix>-<random>``.
            labels: Extra labels for the machine. ``created-by=tinker-cookbook`` is always set.
            org: boxd org. Defaults to BOXD_ORG, then to the org of the API key.
            region: boxd region. Defaults to BOXD_REGION, then to the client's region.
            user: User that runs commands and owns written files.
            max_stream_output_bytes: Default cap on stdout and stderr of ``run_command``.
            client: An ``AsyncBoxd`` client to reuse. Defaults to one built from BOXD_API_KEY.
        """
        if from_snapshot is not None:
            if vcpu is not None or memory is not None:
                raise ValueError(
                    "vcpu and memory cannot be set with from_snapshot: "
                    "a machine started from a snapshot keeps the snapshot's size"
                )
        elif vcpu is None and memory is None:
            vcpu, memory = DEFAULT_VCPU, DEFAULT_MEMORY
        region = region or os.environ.get("BOXD_REGION") or None
        owns_client = client is None
        client = client or boxd.AsyncBoxd(region=region)
        name = f"{name_prefix}-{uuid.uuid4().hex[:10]}"
        try:
            machine = await client.machines.create(
                name,
                org=org or os.environ.get("BOXD_ORG") or None,
                from_snapshot=from_snapshot,
                isolated=True,
                labels={**(labels or {}), **CREATED_BY_LABEL},
                vcpu=vcpu,
                memory=memory,
                auto_suspend_timeout=0,
                delete_after=timeout,
                region=region,
            )
        except BaseException:
            if owns_client:
                with contextlib.suppress(Exception):
                    await asyncio.shield(client.close())
            raise
        logger.info(f"Created boxd sandbox {machine.id} ({name})")
        sandbox = cls(
            client=client,
            machine_id=machine.id,
            user=user,
            max_stream_output_bytes=max_stream_output_bytes,
            region=region,
            owns_client=owns_client,
        )
        try:
            await client.machines.wait_until_ready(machine.id, region=region)
            if setup_command is not None:
                result = await sandbox.run_command(setup_command, timeout=600)
                if result.exit_code != 0:
                    raise SandboxError(
                        f"boxd sandbox setup command failed with exit code {result.exit_code}: "
                        f"{result.stderr.strip()[-2000:]}"
                    )
        except BaseException:
            # Shielded so a cancelled create still removes the machine it started.
            with contextlib.suppress(Exception):
                await asyncio.shield(sandbox.cleanup())
            raise
        return sandbox

    @property
    def sandbox_id(self) -> str:
        return self._machine_id

    def _gone(self, cause: BaseException | str) -> SandboxTerminatedError:
        return SandboxTerminatedError(f"boxd machine {self._machine_id} is gone: {cause}")

    async def _exec(self, script: str, timeout: float) -> boxd.ExecResult:
        """Run a script as ``user``, starting the machine first if it was stopped."""
        if self._deleted:
            raise self._gone("deleted by cleanup()")
        command = ["sudo", "-n", "-H", "-u", self._user, "bash", "-c", script]
        machines = self._client.machines
        try:
            try:
                return await machines.exec(
                    self._machine_id, command, timeout=timeout, region=self._region
                )
            except boxd.ConflictError:
                machine = await machines.get(self._machine_id, region=self._region)
                if machine.status != "stopped":
                    raise
                await machines.start(self._machine_id, region=self._region)
                await machines.wait_until_ready(self._machine_id, region=self._region)
                return await machines.exec(
                    self._machine_id, command, timeout=timeout, region=self._region
                )
        except boxd.NotFoundError as e:
            raise self._gone(e) from e

    async def send_heartbeat(self, timeout: int = 30) -> None:
        await self._exec("true", timeout=timeout)

    async def run_command(
        self,
        command: str,
        workdir: str | None = None,
        timeout: int = 60,
        max_output_bytes: int | None = None,
    ) -> SandboxResult:
        """Run a shell command in the sandbox.

        A command that runs past ``timeout`` is killed and returns exit code -1.
        """
        cap = max_output_bytes if max_output_bytes is not None else self._max_stream_output_bytes
        try:
            result = await self._exec(shell_script(command, workdir, cap), timeout=timeout)
        except SandboxTerminatedError:
            raise
        except Exception as e:
            return SandboxResult(stdout="", stderr=str(e), exit_code=-1)
        return SandboxResult(
            stdout=_as_text(result.stdout),
            stderr=_as_text(result.stderr),
            exit_code=result.exit_code,
        )

    async def read_file(
        self, path: str, max_bytes: int | None = None, timeout: int = 60
    ) -> SandboxResult:
        """Read a file from the sandbox."""
        if max_bytes is not None:
            return await self.run_command(
                f"head -c {int(max_bytes)} {shlex.quote(path)}",
                timeout=timeout,
                max_output_bytes=max_bytes,
            )
        return await self.run_command(f"cat {shlex.quote(path)}", timeout=timeout)

    async def write_file(
        self,
        path: str,
        content: str | bytes = "",
        executable: bool = False,
        timeout: int = 60,
    ) -> SandboxResult:
        """Write content to a file in the sandbox, creating parent directories.

        The content is uploaded to a staging file under /tmp and then moved into place
        as ``user``, so ``path`` can be anywhere ``user`` can write.
        """
        if self._deleted:
            raise self._gone("deleted by cleanup()")
        deadline = time.monotonic() + timeout
        staging = f"/tmp/.tinker-upload-{uuid.uuid4().hex}"
        try:
            await asyncio.wait_for(
                self._client.machines.files.upload(
                    self._machine_id, staging, content, region=self._region
                ),
                timeout=timeout,
            )
        except boxd.MachineFilesystemError as e:
            return SandboxResult(stdout="", stderr=str(e), exit_code=-1)
        except boxd.NotFoundError as e:
            raise self._gone(e) from e
        except Exception as e:
            return SandboxResult(stdout="", stderr=str(e), exit_code=-1)

        quoted_path = shlex.quote(path)
        quoted_staging = shlex.quote(staging)
        cmd = (
            f"mkdir -p {shlex.quote(os.path.dirname(path) or '/')} && "
            f"cat {quoted_staging} > {quoted_path}"
        )
        if executable:
            cmd += f" && chmod +x {quoted_path}"
        cmd = f"{cmd}; rc=$?; rm -f {quoted_staging}; exit $rc"
        remaining = max(1, int(deadline - time.monotonic()))
        return await self.run_command(cmd, timeout=remaining)

    async def cleanup(self) -> None:
        """Delete the boxd machine. Safe to call more than once."""
        try:
            if not self._deleted:
                with contextlib.suppress(boxd.NotFoundError):
                    await self._client.machines.delete(self._machine_id, region=self._region)
                self._deleted = True
        finally:
            if self._owns_client:
                self._owns_client = False
                await self._client.close()


class BoxdSandboxPool:
    """
    Pool of boxd sandboxes for concurrent execution.

    Each sandbox handles one request and is then deleted, so no state carries over
    between requests. The pool keeps ``pool_size`` machines ready in the background.

    If machines cannot be created (a refused API key, a missing snapshot, an invalid
    size, or ``max_create_failures`` failures in a row), ``run_in_workdir`` raises
    ``SandboxError`` instead of waiting for a machine that will not come.

    Configuration via environment variables:
        BOXD_POOL_SIZE: Number of sandboxes in the pool (default: 32)
        BOXD_CREATION_RATE_LIMIT: Max sandbox creations started per second (default: 4)
    """

    def __init__(
        self,
        *,
        pool_size: int | None = None,
        sandbox_timeout_secs: int | None = 1200,
        setup_command: str | None = None,
        from_snapshot: str | None = None,
        vcpu: int | None = None,
        memory: int | str | None = None,
        name_prefix: str = "tinker-cookbook",
        labels: Mapping[str, str] | None = None,
        org: str | None = None,
        region: str | None = None,
        max_create_failures: int = 10,
        client: boxd.AsyncBoxd | None = None,
    ):
        self._pool_size = pool_size or int(os.getenv("BOXD_POOL_SIZE", "32"))
        self._creation_rate_limit = int(os.getenv("BOXD_CREATION_RATE_LIMIT", "4"))
        self._sandbox_timeout_secs = sandbox_timeout_secs
        self._setup_command = setup_command
        self._from_snapshot = from_snapshot
        self._vcpu = vcpu
        self._memory = memory
        self._name_prefix = name_prefix
        self._labels = dict(labels or {})
        self._org = org
        self._region = region or os.environ.get("BOXD_REGION") or None
        self._max_create_failures = max_create_failures
        self._owns_client = client is None
        self._client = client or boxd.AsyncBoxd(region=self._region)
        self._terminated = False
        self._fatal_error: BaseException | None = None
        self._create_failures = 0

        self._warm_pool: asyncio.Queue[BoxdSandbox] = asyncio.Queue()
        self._to_terminate: list[BoxdSandbox] = []
        self._creating: set[asyncio.Task[None]] = set()
        self._active_count = 0

        self._maintainer = asyncio.create_task(self._maintain_pool())

    async def _create(self) -> BoxdSandbox:
        return await BoxdSandbox.create(
            timeout=self._sandbox_timeout_secs,
            vcpu=self._vcpu,
            memory=self._memory,
            from_snapshot=self._from_snapshot,
            setup_command=self._setup_command,
            name_prefix=self._name_prefix,
            labels=self._labels,
            org=self._org,
            region=self._region,
            client=self._client,
        )

    async def _create_into_pool(self) -> None:
        """Create one sandbox and add it to the warm pool (or delete it after terminate)."""
        try:
            sandbox = await self._create()
        except Exception as e:
            self._create_failures += 1
            logger.error(f"Error creating boxd sandbox: {e}")
            if (
                isinstance(e, _FATAL_CREATE_ERRORS)
                or self._create_failures >= self._max_create_failures
            ):
                self._fatal_error = e
            return
        self._create_failures = 0
        if self._terminated:
            self._to_terminate.append(sandbox)
        else:
            self._warm_pool.put_nowait(sandbox)

    async def _maintain_pool(self) -> None:
        """Background task to handle all sandbox creation and termination."""
        while not self._terminated:
            try:
                await self._maintain_pool_step()
            except Exception as e:
                logger.error(f"Error maintaining BoxdSandboxPool: {e}")
            if not self._terminated:
                await asyncio.sleep(1.0)

    async def _delete(self, sandboxes: list[BoxdSandbox]) -> None:
        results = await asyncio.gather(*(sb.cleanup() for sb in sandboxes), return_exceptions=True)
        for sb, result in safezip(sandboxes, results):
            if isinstance(result, BaseException):
                logger.error(f"Error deleting boxd sandbox {sb.sandbox_id}: {result}")

    async def _maintain_pool_step(self) -> None:
        """One round of maintenance: delete used sandboxes, start new creations.

        Creations run in the background, at most ``BOXD_CREATION_RATE_LIMIT`` started
        per round, so a slow create does not hold up the next ones.
        """
        if self._to_terminate:
            to_terminate, self._to_terminate = self._to_terminate, []
            await self._delete(to_terminate)

        if self._terminated or self._fatal_error is not None:
            return
        total = self._warm_pool.qsize() + self._active_count + len(self._creating)
        need = min(self._creation_rate_limit, self._pool_size - total)
        for _ in range(max(need, 0)):
            task = asyncio.create_task(self._create_into_pool())
            self._creating.add(task)
            task.add_done_callback(self._creating.discard)

    async def _get_sandbox(self) -> BoxdSandbox:
        """Take a warm sandbox, failing fast if the pool can no longer create any."""
        getter = asyncio.ensure_future(self._warm_pool.get())
        try:
            while True:
                done, _ = await asyncio.wait({getter}, timeout=1.0)
                if done:
                    return getter.result()
                if self._fatal_error is not None:
                    raise SandboxError(
                        f"BoxdSandboxPool cannot create sandboxes: {self._fatal_error}"
                    ) from self._fatal_error
                if self._terminated:
                    raise SandboxError("BoxdSandboxPool has been terminated.")
        except BaseException:
            if getter.done() and not getter.cancelled():
                # A sandbox arrived as we gave up waiting: it is unused, so keep it.
                sandbox = getter.result()
                if self._terminated:
                    self._to_terminate.append(sandbox)
                else:
                    self._warm_pool.put_nowait(sandbox)
            else:
                getter.cancel()
            raise

    async def run_in_workdir(
        self,
        files: dict[str, str],
        command: list[str],
        timeout: int | None = None,
    ) -> SandboxResult:
        """
        Execute command with files using an available sandbox from the pool.
        If all sandboxes are busy, waits until one becomes available.

        Creates a workdir, writes files, and runs the command.

        Args:
            files: Files to write {filename: content}
            command: Command and arguments (e.g., ["python3", "run.py"])
            timeout: Execution timeout in seconds
        """
        sandbox = await self._get_sandbox()
        self._active_count += 1

        try:
            workdir = f"/workspace/{uuid.uuid4().hex[:12]}"
            result = await sandbox.run_command(
                f"mkdir -p {shlex.quote(workdir)}", timeout=timeout or 60
            )
            if result.exit_code != 0:
                return SandboxResult(
                    stdout="",
                    stderr=f"Failed to create workdir: {workdir}: {result.stderr}",
                    exit_code=result.exit_code,
                )

            if files:
                written = await asyncio.gather(
                    *(
                        sandbox.write_file(f"{workdir}/{filename}", content)
                        for filename, content in files.items()
                    )
                )
                for filename, write_result in safezip(files, written):
                    if write_result.exit_code != 0:
                        return SandboxResult(
                            stdout="",
                            stderr=f"Failed to write {filename}: {write_result.stderr}",
                            exit_code=write_result.exit_code,
                        )
            return await sandbox.run_command(
                shlex.join(command),
                workdir=workdir,
                timeout=timeout or self._sandbox_timeout_secs or 600,
            )
        finally:
            self._active_count -= 1
            self._to_terminate.append(sandbox)

    async def terminate(self) -> None:
        """Stop the pool and delete all of its sandboxes."""
        self._terminated = True
        with contextlib.suppress(Exception):
            await self._maintainer
        if self._creating:
            await asyncio.gather(*self._creating, return_exceptions=True)

        while self._active_count > 0:
            await asyncio.sleep(0.5)

        all_sandboxes = list(self._to_terminate)
        self._to_terminate = []
        while not self._warm_pool.empty():
            try:
                all_sandboxes.append(self._warm_pool.get_nowait())
            except asyncio.QueueEmpty:
                break
        await self._delete(all_sandboxes)
        if self._owns_client:
            self._owns_client = False
            await self._client.close()
