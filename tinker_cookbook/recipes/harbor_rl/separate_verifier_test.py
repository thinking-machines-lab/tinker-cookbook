"""Tests for offline Harbor grading with a separate verifier."""

from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from tinker_cookbook.recipes.harbor_rl.separate_verifier import (
    HarborGradingError,
    SeparateHarborReward,
    SeparateVerifierConfig,
)
from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult

ARTIFACT = "/app/output/config.json"


@pytest.mark.asyncio
@pytest.mark.parametrize("score", ["1", "0", None])
async def test_separate_grading(monkeypatch: pytest.MonkeyPatch, score: str | None) -> None:
    events = []
    payload = b'{"layout": []}\n'
    agent = Mock(spec=ModalSandbox)
    verifier = Mock(spec=ModalSandbox)
    agent.read_artifact.side_effect = lambda path, max_bytes: payload
    agent.cleanup.side_effect = lambda: events.append("agent stopped")
    verifier.run_command.return_value = SandboxResult(stdout="", stderr="", exit_code=0)
    verifier.write_file.return_value = SandboxResult(stdout="", stderr="", exit_code=0)
    verifier.read_file.side_effect = lambda path: SandboxResult(
        stdout=score or "", stderr="", exit_code=0 if score is not None else 1
    )
    verifier.cleanup.side_effect = lambda: events.append("verifier stopped")

    async def create_verifier(image_ref: str, timeout: int) -> ModalSandbox:
        events.append("verifier started")
        assert (image_ref, timeout) == ("test/verifier", 180)
        return verifier

    monkeypatch.setattr(
        "tinker_cookbook.recipes.harbor_rl.separate_verifier.create_verifier", create_verifier
    )
    reward = SeparateHarborReward(
        sandbox=agent,
        config=SeparateVerifierConfig("test/agent", "test/verifier", PurePosixPath(ARTIFACT), 180),
    )
    if score is None:
        with pytest.raises(HarborGradingError, match="missing reward"):
            await reward([])
    else:
        assert (await reward([]))[0] == float(score)
    assert events == ["agent stopped", "verifier started", "verifier stopped"]
    assert verifier.write_file.await_args.args == (ARTIFACT, payload)
    agent.run_command.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_shutdown_does_not_start_verifier(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = Mock(spec=ModalSandbox)
    agent.read_artifact.return_value = b"{}"
    agent.cleanup.side_effect = RuntimeError("shutdown failed")
    create = AsyncMock()
    monkeypatch.setattr(
        "tinker_cookbook.recipes.harbor_rl.separate_verifier.create_verifier", create
    )
    reward = SeparateHarborReward(
        sandbox=agent,
        config=SeparateVerifierConfig("test/agent", "test/verifier", PurePosixPath(ARTIFACT), 180),
    )
    with pytest.raises(RuntimeError, match="shutdown failed"):
        await reward([])
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_artifact_size_checked_before_read() -> None:
    fs = Mock()
    fs.stat.aio = AsyncMock(
        return_value=SimpleNamespace(type=SimpleNamespace(value="file"), size=9)
    )
    fs.read_bytes.aio = AsyncMock()
    sandbox = object.__new__(ModalSandbox)
    sandbox._sandbox = Mock(filesystem=fs)
    with pytest.raises(ValueError, match="exceeds"):
        await sandbox.read_artifact(ARTIFACT, 8)
    fs.read_bytes.aio.assert_not_awaited()


def _task_config() -> dict[str, object]:
    image = f"test/image@sha256:{'a' * 64}"
    return {
        "artifacts": [ARTIFACT],
        "environment": {"docker_image": image},
        "verifier": {
            "environment_mode": "separate",
            "environment": {"docker_image": image},
            "timeout_sec": 180,
        },
    }


@pytest.mark.asyncio
async def test_separate_task_uses_modal_factory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tinker_cookbook.recipes.harbor_rl import harbor_env

    task = harbor_env.HarborTask("layout-replay", "", tmp_path, _task_config())
    agent = Mock(spec=ModalSandbox)
    create = AsyncMock(return_value=agent)
    monkeypatch.setattr(harbor_env, "create_agent", create)

    sandbox, reward = await harbor_env.create_task_sandbox(
        task, harbor_env.default_sandbox_factory, 600, 60
    )
    assert sandbox is agent
    assert isinstance(reward, SeparateHarborReward)
    assert reward.config.timeout == 180
    create.assert_awaited_once_with(reward.config, 600)


@pytest.mark.asyncio
async def test_separate_task_rejects_custom_factory(tmp_path: Path) -> None:
    from tinker_cookbook.recipes.harbor_rl import harbor_env

    task = harbor_env.HarborTask("layout-replay", "", tmp_path, _task_config())
    factory = AsyncMock()
    with pytest.raises(ValueError, match="default Modal runner"):
        await harbor_env.create_task_sandbox(task, factory, 600, 60)
    factory.assert_not_awaited()
