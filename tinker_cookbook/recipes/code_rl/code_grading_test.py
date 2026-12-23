"""Final grading must distinguish an unavailable sandbox from wrong code."""

import contextlib
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest

from tinker_cookbook.exceptions import SandboxError
from tinker_cookbook.recipes.code_rl import code_grading
from tinker_cookbook.recipes.code_rl.deepcoder_tool import DeepcoderReward, DeepcoderTask
from tinker_cookbook.renderers.base import Message
from tinker_cookbook.sandbox import SandboxBackend, SandboxFusionClient, SandboxTerminatedError

TASK = DeepcoderTask(problem="Return one", tests=[{"input": "", "output": "1"}])
HISTORY: list[Message] = [{"role": "assistant", "content": "```python\nprint(1)\n```"}]


def _fusion_response(monkeypatch, *, status=200, data=None, transport_error=None):
    client = SandboxFusionClient()
    if transport_error is not None:
        monkeypatch.setattr(client, "_get_session", AsyncMock(side_effect=transport_error))
    else:
        response = Mock(status=status)
        response.text = AsyncMock(return_value="unavailable")
        response.json = AsyncMock(return_value=data)
        session = Mock(post=Mock(return_value=contextlib.nullcontext(response)))
        monkeypatch.setattr(client, "_get_session", AsyncMock(return_value=session))
    monkeypatch.setattr(code_grading, "_get_sandboxfusion_client", lambda: client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        {"status": 503},
        {"data": {"status": "SandboxError", "message": "sandbox unavailable"}},
        {"transport_error": aiohttp.ClientConnectionError("connection failed")},
    ],
)
async def test_fusion_infra_failure_opt_in_reaches_rollout(monkeypatch, kwargs):
    _fusion_response(monkeypatch, **kwargs)
    legacy = DeepcoderReward(TASK, sandbox_backend=SandboxBackend.SANDBOXFUSION)
    strict = DeepcoderReward(
        TASK, sandbox_backend=SandboxBackend.SANDBOXFUSION, raise_on_sandbox_error=True
    )
    assert await legacy(HISTORY) == (0.0, {"format": 1.0, "correct": 0.0})
    with pytest.raises(SandboxError):
        await strict(HISTORY)


@pytest.mark.asyncio
@pytest.mark.parametrize("passed", [False, True])
async def test_fusion_completed_test_still_scores(monkeypatch, passed):
    _fusion_response(monkeypatch, data={"status": "Success" if passed else "Failed"})
    strict = DeepcoderReward(
        TASK, sandbox_backend=SandboxBackend.SANDBOXFUSION, raise_on_sandbox_error=True
    )
    assert await strict(HISTORY) == (float(passed), {"format": 1.0, "correct": float(passed)})


@pytest.mark.asyncio
async def test_modal_termination_reaches_strict_final_reward(monkeypatch):
    check = AsyncMock(side_effect=SandboxTerminatedError("sandbox terminated"))
    monkeypatch.setattr(code_grading, "_check_with_modal", check)
    legacy = DeepcoderReward(TASK, sandbox_backend=SandboxBackend.MODAL)
    strict = DeepcoderReward(
        TASK, sandbox_backend=SandboxBackend.MODAL, raise_on_sandbox_error=True
    )
    assert await legacy(HISTORY) == (0.0, {"format": 1.0, "correct": 0.0})
    with pytest.raises(SandboxTerminatedError):
        await strict(HISTORY)


@pytest.mark.asyncio
async def test_no_code_block_still_receives_format_penalty():
    reward = DeepcoderReward(TASK, raise_on_sandbox_error=True)
    assert await reward([{"role": "assistant", "content": "I don't know."}]) == (
        -0.1,
        {"format": 0.0, "correct": 0.0},
    )
