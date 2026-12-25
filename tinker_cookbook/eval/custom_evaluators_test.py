"""Offline import-safety and explicit demonstration controls."""

import asyncio
import importlib
import sys
from collections.abc import Callable
from concurrent.futures import Future
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
import tinker
from tinker import types
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture

from tinker_cookbook import tokenizer_utils
from tinker_cookbook.messages import Message
from tinker_cookbook.model_info import get_default_renderer

_MODULE = "tinker_cookbook.eval.custom_evaluators"


@pytest.fixture
def external_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []

    def deny(operation: str) -> Callable[..., None]:
        def blocked(*args: object, **kwargs: object) -> None:
            calls.append(operation)
            raise AssertionError(f"Unexpected external operation: {operation}")

        return blocked

    monkeypatch.setattr(tokenizer_utils, "get_tokenizer", deny("get_tokenizer"))
    monkeypatch.setattr(tinker.ServiceClient, "__init__", deny("ServiceClient"))
    monkeypatch.setattr(
        tinker.ServiceClient, "create_sampling_client", deny("create_sampling_client")
    )
    monkeypatch.setattr(tinker.SamplingClient, "sample", deny("sample"))
    return calls


def _fresh_import(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> ModuleType:
    monkeypatch.delitem(sys.modules, _MODULE, raising=False)
    package = importlib.import_module("tinker_cookbook.eval")
    monkeypatch.delattr(package, "custom_evaluators", raising=False)

    def cleanup_import() -> None:
        sys.modules.pop(_MODULE, None)
        package.__dict__.pop("custom_evaluators", None)

    request.addfinalizer(cleanup_import)
    return importlib.import_module(_MODULE)


def test_import_does_not_initialize_demo(
    monkeypatch: pytest.MonkeyPatch,
    external_calls: list[str],
    request: pytest.FixtureRequest,
) -> None:
    module = _fresh_import(monkeypatch, request)
    assert callable(module.CustomEvaluator)
    assert callable(module.main)
    assert len(module.QA_DATASET) == 3
    assert external_calls == []


def test_import_inside_running_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    external_calls: list[str],
    request: pytest.FixtureRequest,
) -> None:
    async def import_example() -> ModuleType:
        return _fresh_import(monkeypatch, request)

    module = asyncio.run(import_example())
    assert module.grader_fn("The capital is PARIS.", "Paris")
    assert external_calls == []


def test_explicit_main_preserves_demo_flow(
    monkeypatch: pytest.MonkeyPatch,
    external_calls: list[str],
    capsys: pytest.CaptureFixture[str],
    request: pytest.FixtureRequest,
) -> None:
    module = _fresh_import(monkeypatch, request)
    events: list[tuple[object, ...]] = []
    prompts: list[list[Message]] = []
    samples: list[tuple[types.ModelInput, int, types.SamplingParams]] = []
    responses = ["Paris", "Munich", "Rome"]

    class FakeRenderer:
        def stop(self) -> list[str]:
            return ["<stop>"]

    def render_prompt(
        renderer: FakeRenderer, messages: list[Message]
    ) -> tuple[types.ModelInput, None]:
        prompts.append(messages)
        return types.ModelInput.from_ints([len(prompts)]), None

    def parse_reply(parser: None, tokens: list[int]) -> Message:
        return {"role": "assistant", "content": responses[tokens[0] - 1]}

    class FakeSamplingClient:
        def sample(
            self,
            *,
            prompt: types.ModelInput,
            num_samples: int,
            sampling_params: types.SamplingParams,
        ) -> AwaitableConcurrentFuture[SimpleNamespace]:
            samples.append((prompt, num_samples, sampling_params))
            future: Future[SimpleNamespace] = Future()
            future.set_result(SimpleNamespace(sequences=[SimpleNamespace(tokens=[len(samples)])]))
            return AwaitableConcurrentFuture(future)

    class FakeServiceClient:
        def create_sampling_client(
            self, *, base_model: str
        ) -> AwaitableConcurrentFuture[FakeSamplingClient]:
            events.append(("sampling_client", base_model))
            future: Future[FakeSamplingClient] = Future()
            future.set_result(FakeSamplingClient())
            return AwaitableConcurrentFuture(future)

    def disable_thinking() -> FakeRenderer:
        events.append(("renderer", "Qwen35.disable_thinking"))
        return FakeRenderer()

    def service_client() -> FakeServiceClient:
        events.append(("service_client",))
        return FakeServiceClient()

    monkeypatch.setattr(
        module,
        "renderers",
        SimpleNamespace(Qwen35=SimpleNamespace(disable_thinking=disable_thinking)),
    )
    monkeypatch.setattr(module, "_render_prompt", render_prompt)
    monkeypatch.setattr(module, "parse_reply", parse_reply)
    monkeypatch.setattr(tinker, "ServiceClient", service_client)

    asyncio.run(module.main())

    assert events == [
        ("renderer", "Qwen35.disable_thinking"),
        ("service_client",),
        ("sampling_client", "Qwen/Qwen3.5-9B"),
    ]
    assert prompts == [[{"role": "user", "content": row["input"]}] for row in module.QA_DATASET]
    assert len(samples) == 3
    for index, (prompt, num_samples, params) in enumerate(samples, start=1):
        assert prompt.to_ints() == [index]
        assert num_samples == 1
        assert params.max_tokens == 100
        assert params.temperature == 0.7
        assert params.top_p == 1.0
        assert params.stop == ["<stop>"]
    assert capsys.readouterr().out == f"{{'accuracy': {2 / 3}}}\n"
    assert external_calls == []


def test_cut_off_reply_is_graded_on_its_text(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    module = _fresh_import(monkeypatch, request)
    renderer = get_default_renderer("Qwen/Qwen3.5-9B")
    # No end token: the reply hit max_tokens.
    tokens = renderer.tokenizer.encode_ordinary("The capital is Paris, a city")
    sampling_client = SimpleNamespace(
        sample=AsyncMock(return_value=SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens)]))
    )
    evaluator = module.CustomEvaluator(
        dataset=[{"input": "What is the capital of France?", "output": "Paris"}],
        grader_fn=module.grader_fn,
        renderer=renderer,
    )

    metrics = asyncio.run(evaluator(cast(tinker.SamplingClient, sampling_client)))

    assert metrics == {"accuracy": 1.0}
