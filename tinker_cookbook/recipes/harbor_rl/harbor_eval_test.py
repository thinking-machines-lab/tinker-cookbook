"""Exercise grading errors through Harbor's standalone evaluation entry point."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from tinker_cookbook.recipes.harbor_rl import eval as harbor_eval
from tinker_cookbook.recipes.harbor_rl import harbor_env, separate_verifier
from tinker_cookbook.sandbox.modal_sandbox import ModalSandbox
from tinker_cookbook.sandbox.sandbox_interface import SandboxResult


@pytest.mark.asyncio
async def test_missing_score_is_reported_as_an_eval_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = f"test/image@sha256:{'c' * 64}"
    task = harbor_env.HarborTask(
        "layout-replay",
        "Write a layout.",
        tmp_path,
        {
            "artifacts": ["/app/output/config.json"],
            "environment": {"docker_image": image},
            "verifier": {"environment_mode": "separate"},
        },
    )
    agent = Mock(spec=ModalSandbox)
    agent.read_artifact.return_value = b"{}"
    grader = Mock(spec=ModalSandbox)
    grader.run_command.return_value = SandboxResult(stdout="", stderr="", exit_code=0)
    grader.write_file.return_value = SandboxResult(stdout="", stderr="", exit_code=0)
    grader.read_file.return_value = SandboxResult(stdout="", stderr="", exit_code=1)
    monkeypatch.setattr(harbor_env, "create_agent", AsyncMock(return_value=agent))
    monkeypatch.setattr(separate_verifier, "create_verifier", AsyncMock(return_value=grader))
    monkeypatch.setattr(harbor_eval, "_initial_messages", lambda *_: [])
    monkeypatch.setattr(harbor_eval, "build_agent_tool_env", lambda **kwargs: kwargs["reward_fn"])

    async def finish_rollout(_policy, reward_fn):
        await reward_fn([])

    monkeypatch.setattr(harbor_eval, "do_single_rollout", finish_rollout)
    result = await harbor_eval.evaluate_task(
        task,
        Mock(),
        Mock(),
        harbor_env.default_sandbox_factory,
        harbor_eval.EvalConfig(),
        tmp_path,
        asyncio.Lock(),
    )

    assert result.error == "missing reward file from Harbor verifier"
    assert (tmp_path / "asummary.txt").read_text().rstrip().endswith("ERROR")
    assert result.error in (tmp_path / "aerr.txt").read_text()
    grader.cleanup.assert_awaited_once()
