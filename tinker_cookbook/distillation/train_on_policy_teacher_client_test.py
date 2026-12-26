"""Regression tests for teacher sampling client creation in on-policy distillation."""

from __future__ import annotations

from typing import Any, cast

import tinker

from tinker_cookbook.distillation.datasets import TeacherConfig
from tinker_cookbook.distillation.train_on_policy import _create_teacher_sampling_client


class _FakeFuture:
    def __init__(self, value: Any):
        self._value = value

    def result(self) -> Any:
        return self._value


class _RecordingServiceClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, str | None]] = []

    def create_sampling_client(
        self,
        *,
        base_model: str | None = None,
        model_path: str | None = None,
    ) -> _FakeFuture:
        call = {"base_model": base_model, "model_path": model_path}
        self.calls.append(call)
        return _FakeFuture(call)


def test_teacher_with_checkpoint_creates_single_sampling_client():
    service_client = _RecordingServiceClient()
    teacher_config = TeacherConfig(
        base_model="Qwen/Qwen3.8-27B",
        load_checkpoint_path="tinker://run/sampler_weights/final",
    )

    client = _create_teacher_sampling_client(
        cast(tinker.ServiceClient, service_client),
        teacher_config,
    )

    assert service_client.calls == [
        {
            "base_model": "Qwen/Qwen3.8-27B",
            "model_path": "tinker://run/sampler_weights/final",
        }
    ]
    assert client == service_client.calls[0]


def test_teacher_without_checkpoint_creates_base_sampling_client():
    service_client = _RecordingServiceClient()
    teacher_config = TeacherConfig(base_model="Qwen/Qwen3.8-27B")

    client = _create_teacher_sampling_client(
        cast(tinker.ServiceClient, service_client),
        teacher_config,
    )

    assert service_client.calls == [
        {
            "base_model": "Qwen/Qwen3.8-27B",
            "model_path": None,
        }
    ]
    assert client == service_client.calls[0]
