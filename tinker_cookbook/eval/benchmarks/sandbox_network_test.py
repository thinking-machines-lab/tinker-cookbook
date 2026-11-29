"""Offline tests: MBPP and LiveCodeBench sandboxes are created with network blocked.

Modal calls are mocked; no network or Modal credentials are needed.
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from datasets import Dataset

import tinker_cookbook.eval.benchmarks._livecodebench as lcb_mod
import tinker_cookbook.eval.benchmarks.mbpp as mbpp_mod
from tinker_cookbook.eval.benchmarks._common import get_sandbox_factory
from tinker_cookbook.rl.message_env import EnvFromMessageEnv
from tinker_cookbook.sandbox import modal_sandbox


class _FakeModal:
    """Records Modal Sandbox.create / App.lookup calls."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.create_aio = AsyncMock(return_value=MagicMock(object_id="sb-test"))
        self.lookup_aio = AsyncMock(return_value=MagicMock(name="app"))
        monkeypatch.setattr(
            modal_sandbox.modal.Sandbox, "create", SimpleNamespace(aio=self.create_aio)
        )
        monkeypatch.setattr(modal_sandbox.modal.App, "lookup", SimpleNamespace(aio=self.lookup_aio))

    def create_kwargs(self) -> dict[str, Any]:
        assert self.create_aio.await_count == 1
        call = self.create_aio.await_args
        assert call is not None
        return dict(call.kwargs)


def _config(sandbox_factory: Any = None) -> Any:
    return SimpleNamespace(sandbox_factory=sandbox_factory, system_prompt=None, max_examples=None)


def _make_mbpp_sandbox(monkeypatch: pytest.MonkeyPatch, config: Any) -> Any:
    ds = Dataset.from_list(
        [{"prompt": "Add two numbers.", "test_list": ["assert add(1, 2) == 3"], "task_id": 1}]
    )
    monkeypatch.setattr(mbpp_mod, "load_benchmark_dataset", lambda *a, **k: ds)
    envs = mbpp_mod.MBPPBenchmarkBuilder().make_envs(MagicMock(), config)
    # EnvFromMessageEnv wraps the MBPPMessageEnv, which holds the factory.
    env = envs[0]
    assert isinstance(env, EnvFromMessageEnv)
    assert isinstance(env.message_env, mbpp_mod.MBPPMessageEnv)
    return env.message_env.sandbox_factory


def _make_lcb_sandbox(monkeypatch: pytest.MonkeyPatch, config: Any) -> Any:
    row = {
        "question_content": "Print the input.",
        "starter_code": "",
        "input_output": '{"inputs": ["1\\n"], "outputs": ["1\\n"]}',
        "difficulty": "easy",
    }
    ds = Dataset.from_list([row])
    monkeypatch.setattr(lcb_mod, "load_benchmark_dataset", lambda *a, **k: ds)
    envs = lcb_mod.LiveCodeBenchBenchmarkBuilder().make_envs(MagicMock(), config)
    env = envs[0]
    assert isinstance(env, lcb_mod.LiveCodeBenchEnv)
    return env.sandbox_factory


@pytest.mark.parametrize("make", [_make_mbpp_sandbox, _make_lcb_sandbox])
def test_builtin_modal_factory_blocks_network(monkeypatch: pytest.MonkeyPatch, make: Any) -> None:
    fake = _FakeModal(monkeypatch)
    factory = make(monkeypatch, _config())
    asyncio.run(factory())
    assert fake.create_kwargs()["block_network"] is True


@pytest.mark.parametrize("make", [_make_mbpp_sandbox, _make_lcb_sandbox])
def test_custom_factory_is_passed_through_unchanged(
    monkeypatch: pytest.MonkeyPatch, make: Any
) -> None:
    fake = _FakeModal(monkeypatch)

    async def custom() -> str:
        return "custom"

    factory = make(monkeypatch, _config(sandbox_factory=custom))
    assert asyncio.run(factory()) == "custom"
    assert factory is custom
    assert fake.create_aio.await_count == 0


def test_default_factory_without_opt_in_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """SWE-bench / Terminal-Bench use the default; they must keep the old Modal call."""
    fake = _FakeModal(monkeypatch)
    factory = get_sandbox_factory(_config())
    assert callable(factory)
    invocation = factory()
    assert inspect.iscoroutine(invocation)
    asyncio.run(invocation)
    kwargs = fake.create_kwargs()
    assert "block_network" not in kwargs
    assert kwargs["timeout"] == 1800


def test_create_default_call_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModal(monkeypatch)
    asyncio.run(modal_sandbox.ModalSandbox.create())
    assert "block_network" not in fake.create_kwargs()


def test_create_block_network_is_keyword_only() -> None:
    parameter = inspect.signature(modal_sandbox.ModalSandbox.create).parameters["block_network"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY


def test_block_network_failure_is_not_retried_without_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail closed: if Modal rejects the policy, do not fall back to an open sandbox."""
    fake = _FakeModal(monkeypatch)
    fake.create_aio.side_effect = TypeError("unexpected keyword argument 'block_network'")
    factory = _make_mbpp_sandbox(monkeypatch, _config())
    with pytest.raises(TypeError):
        asyncio.run(factory())
    assert fake.create_kwargs()["block_network"] is True
