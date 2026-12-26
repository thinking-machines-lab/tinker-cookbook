"""Unit tests for multi-teacher on-policy distillation KL controls."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any, cast

import chz
import pytest
import tinker
import torch

from tinker_cookbook.completers import TokensWithLogprobs
from tinker_cookbook.distillation.datasets import DistillationDatasetConfig, TeacherConfig
from tinker_cookbook.distillation.train_on_policy import (
    Config,
    do_train_step_and_get_sampling_client,
    incorporate_kl_penalty,
    prepare_minibatch,
)
from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.rl.types import (
    RLDataset,
    RLDatasetBuilder,
    RolloutLoop,
    Trajectory,
    TrajectoryGroup,
    Transition,
)


class _FakeFuture:
    def __init__(self, value: Any):
        self._value = value

    def coroutine(self):
        async def _coro():
            return self._value

        return _coro()


class _FakeTeacherClient:
    def __init__(self, logprobs_fn):
        self._logprobs_fn = logprobs_fn
        self.calls: list[list[int]] = []

    def compute_logprobs(self, sequence_input: tinker.ModelInput) -> _FakeFuture:
        tokens = sequence_input.to_ints()
        self.calls.append(tokens)
        return _FakeFuture(self._logprobs_fn(tokens))


class _FakeRolloutLoop(RolloutLoop):
    def __init__(self, tags: list[str]):
        self._tags = tags

    async def run(self, policy):
        raise NotImplementedError

    def logging_tags(self) -> list[str]:
        return list(self._tags)


@chz.chz
class _DummyDatasetBuilder(RLDatasetBuilder):
    async def __call__(self) -> tuple[RLDataset, RLDataset | None]:
        raise NotImplementedError

    def get_renderer(self):
        raise NotImplementedError


class _FakeTokenizer:
    def decode(self, tokens: Sequence[int]) -> str:
        return " ".join(str(t) for t in tokens)


def _make_datum(
    *,
    prompt_tokens: list[int],
    action_tokens: list[int],
    student_logprobs: list[float],
    advantages: list[float] | None = None,
) -> tinker.Datum:
    full_tokens = prompt_tokens + action_tokens
    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    prompt_len = len(prompt_tokens)
    mask = [0] * (prompt_len - 1) + [1] * len(action_tokens)
    padded_logprobs = [0.0] * (prompt_len - 1) + student_logprobs
    padded_adv = (
        [0.0] * len(target_tokens) if advantages is None else [0.0] * (prompt_len - 1) + advantages
    )
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(
                torch.tensor(target_tokens, dtype=torch.int64)
            ),
            "logprobs": tinker.TensorData.from_torch(
                torch.tensor(padded_logprobs, dtype=torch.float32)
            ),
            "advantages": tinker.TensorData.from_torch(
                torch.tensor(padded_adv, dtype=torch.float32)
            ),
            "mask": tinker.TensorData.from_torch(torch.tensor(mask, dtype=torch.int64)),
        },
    )


def _make_trajectory_group(
    *,
    prompt_tokens: list[int],
    action_tokens: list[int],
    logprobs: list[float],
    reward: float = 0.0,
) -> TrajectoryGroup:
    transition = Transition(
        ob=tinker.ModelInput.from_ints(prompt_tokens),
        ac=TokensWithLogprobs(tokens=action_tokens, maybe_logprobs=logprobs),
        reward=reward,
        episode_done=True,
    )
    return TrajectoryGroup(
        trajectories_G=[Trajectory(transitions=[transition], final_ob=tinker.ModelInput.empty())],
        final_rewards_G=[0.0],
        metrics_G=[{}],
    )


def test_per_dataset_kl_penalty_coef_and_zero_skip():
    d0 = _make_datum(prompt_tokens=[10, 11], action_tokens=[12, 13], student_logprobs=[-1.0, -2.0])
    d1 = _make_datum(prompt_tokens=[20, 21], action_tokens=[22, 23], student_logprobs=[-1.0, -2.0])
    d2 = _make_datum(prompt_tokens=[30, 31], action_tokens=[32, 33], student_logprobs=[-1.0, -2.0])

    # Teacher logprobs: reverse KL = student - teacher = [1.0, 2.0] on action positions.
    t0 = _FakeTeacherClient(lambda seq: [None, None, -2.0, -4.0])
    t1 = _FakeTeacherClient(lambda seq: [None, None, -2.0, -4.0])
    t2 = _FakeTeacherClient(lambda seq: [None, None, -2.0, -4.0])

    metrics = asyncio.run(
        incorporate_kl_penalty(
            data_D=[d0, d1, d2],
            teacher_clients_D=cast(list[tinker.SamplingClient], [t0, t1, t2]),
            dataset_indices_D=[0, 1, 2],
            kl_penalty_coef=1.0,
            kl_discount_factor=0.0,
            kl_penalty_coef_by_dataset=[None, 0.5, 0.0],
        )
    )

    # Dataset 0 falls back to global 1.0 -> advantages = [0, -1.0, -2.0]
    assert torch.allclose(
        d0.loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, -1.0, -2.0]),
    )
    # Dataset 1 uses override 0.5 -> advantages = [0, -0.5, -1.0]
    assert torch.allclose(
        d1.loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, -0.5, -1.0]),
    )
    # Dataset 2 has coef 0.0 -> untouched advantages and teacher not called
    assert torch.allclose(
        d2.loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, 0.0, 0.0]),
    )
    assert len(t0.calls) == 1
    assert len(t1.calls) == 1
    assert len(t2.calls) == 0

    assert metrics["teacher_kl"] == pytest.approx(1.5)
    assert metrics["teacher_kl/dataset_0"] == pytest.approx(1.5)
    assert metrics["teacher_kl/dataset_1"] == pytest.approx(1.5)
    assert "teacher_kl/dataset_2" not in metrics


def test_incorporate_kl_penalty_handles_none_teacher_logprobs_and_clipping():
    # Student logprobs [-1.0, -20.0] vs teacher [-25.0, -1.0]:
    # rev_kl = [24.0, -19.0], raw kl_adv = [-24.0, +19.0], clipped to [-10.0, +10.0].
    datum = _make_datum(
        prompt_tokens=[1, 2, 3],
        action_tokens=[4, 5],
        student_logprobs=[-1.0, -20.0],
    )
    # Prompt positions carry None (e.g., multimodal/masked tokens returned by compute_logprobs).
    teacher = _FakeTeacherClient(lambda seq: [None, None, None, -25.0, -1.0])

    metrics = asyncio.run(
        incorporate_kl_penalty(
            data_D=[datum],
            teacher_clients_D=cast(list[tinker.SamplingClient], [teacher]),
            dataset_indices_D=[0],
            kl_penalty_coef=1.0,
            kl_discount_factor=0.0,
            kl_advantage_clip=10.0,
        )
    )

    assert torch.allclose(
        datum.loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, 0.0, -10.0, 10.0]),
    )
    assert metrics["teacher_kl"] == pytest.approx(2.5)


def test_incorporate_kl_penalty_empty_and_zero_mask_safe():
    metrics_empty = asyncio.run(
        incorporate_kl_penalty(
            data_D=[],
            teacher_clients_D=[],
            dataset_indices_D=[],
            kl_penalty_coef=1.0,
            kl_discount_factor=0.0,
        )
    )
    assert metrics_empty == {}

    # Datum with all-zero mask does not divide by zero.
    zero_mask_datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.tensor([2, 3], dtype=torch.int64)),
            "logprobs": tinker.TensorData.from_torch(torch.tensor([0.0, 0.0], dtype=torch.float32)),
            "advantages": tinker.TensorData.from_torch(
                torch.tensor([0.0, 0.0], dtype=torch.float32)
            ),
            "mask": tinker.TensorData.from_torch(torch.tensor([0, 0], dtype=torch.int64)),
        },
    )
    teacher = _FakeTeacherClient(lambda seq: [None, -1.0, -1.0])
    metrics_zero = asyncio.run(
        incorporate_kl_penalty(
            data_D=[zero_mask_datum],
            teacher_clients_D=cast(list[tinker.SamplingClient], [teacher]),
            dataset_indices_D=[0],
            kl_penalty_coef=1.0,
            kl_discount_factor=0.0,
        )
    )
    assert metrics_zero["teacher_kl"] == 0.0


def test_prepare_minibatch_activates_kl_when_only_dataset_override_is_positive():
    groups = [
        _make_trajectory_group(prompt_tokens=[10, 11], action_tokens=[12], logprobs=[-1.0]),
        _make_trajectory_group(prompt_tokens=[20, 21], action_tokens=[22], logprobs=[-1.0]),
    ]
    loops = [_FakeRolloutLoop(["d0"]), _FakeRolloutLoop(["d1"])]
    t0 = _FakeTeacherClient(lambda seq: [None, -0.5, -3.0])
    t1 = _FakeTeacherClient(lambda seq: [None, -0.5, -3.0])

    data_D, metrics = asyncio.run(
        prepare_minibatch(
            rollout_loops_P=loops,
            trajectory_groups_P=groups,
            tokenizer=cast(Any, _FakeTokenizer()),
            dataset_indices_P=[0, 1],
            teacher_clients=cast(list[tinker.SamplingClient], [t0, t1]),
            kl_penalty_coef=0.0,
            kl_discount_factor=0.0,
            kl_penalty_coef_by_dataset=[0.0, 0.25],
        )
    )

    assert len(t0.calls) == 0
    assert len(t1.calls) == 1
    assert torch.allclose(
        data_D[0].loss_fn_inputs["advantages"].to_torch(), torch.tensor([0.0, 0.0])
    )
    # rev_kl = -1.0 - (-3.0) = 2.0; advantage = -0.25 * 2.0 = -0.5
    assert torch.allclose(
        data_D[1].loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, -0.5]),
    )
    assert metrics["teacher_kl/dataset_1"] == pytest.approx(2.0)


def test_do_train_step_wires_per_dataset_kl_and_clip(tmp_path, monkeypatch):
    groups = [
        _make_trajectory_group(
            prompt_tokens=[10, 11], action_tokens=[12, 13], logprobs=[-1.0, -1.0]
        ),
        _make_trajectory_group(prompt_tokens=[20, 21], action_tokens=[22], logprobs=[-1.0]),
    ]
    loops = [_FakeRolloutLoop(["math"]), _FakeRolloutLoop(["chat"])]
    t0 = _FakeTeacherClient(lambda seq: [None, None, -3.0, -3.0])
    t1 = _FakeTeacherClient(lambda seq: [None, None, -3.0])

    config = Config(
        learning_rate=1e-5,
        dataset_configs=[
            DistillationDatasetConfig(
                dataset_builder=_DummyDatasetBuilder(),
                teacher_config=TeacherConfig(base_model="fake/t0"),
                groups_per_batch=1,
                kl_penalty_coef=1.0,
            ),
            DistillationDatasetConfig(
                dataset_builder=_DummyDatasetBuilder(),
                teacher_config=TeacherConfig(base_model="fake/t1"),
                groups_per_batch=1,
                kl_penalty_coef=0.5,
            ),
        ],
        model_name="fake/student",
        recipe_name="test_opd",
        max_tokens=16,
        log_path=str(tmp_path),
        kl_penalty_coef=1.0,
        kl_advantage_clip=1.5,
    )

    seen_data: list[tinker.Datum] = []

    async def _fake_train_step(*, data_D, **kwargs):
        seen_data.extend(data_D)
        return [d.loss_fn_inputs["logprobs"].to_torch() for d in data_D]

    async def _fake_compute_full_batch(*args, **kwargs):
        return object(), {"optim/dummy": 1.0}

    monkeypatch.setattr("tinker_cookbook.distillation.train_on_policy.train_step", _fake_train_step)
    monkeypatch.setattr(
        "tinker_cookbook.distillation.train_on_policy.compute_full_batch_metrics_and_get_sampling_client",
        _fake_compute_full_batch,
    )

    _sampler, metrics = asyncio.run(
        do_train_step_and_get_sampling_client(
            config=config,
            i_batch=0,
            training_client=cast(Any, None),
            checkpoint_mgr=cast(Any, None),
            service_client=cast(Any, None),
            tokenizer=cast(Any, _FakeTokenizer()),
            rollout_loops_P=loops,
            trajectory_groups_P=groups,
            dataset_indices_P=[0, 1],
            teacher_clients=cast(list[tinker.SamplingClient], [t0, t1]),
        )
    )

    assert len(seen_data) == 2
    # Dataset 0 raw kl_adv = -1.0 * 2.0 = -2.0, clipped to -1.5.
    assert torch.allclose(
        seen_data[0].loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, -1.5, -1.5]),
    )
    # Dataset 1 raw kl_adv = -0.5 * 2.0 = -1.0, within [-1.5, 1.5].
    assert torch.allclose(
        seen_data[1].loss_fn_inputs["advantages"].to_torch(),
        torch.tensor([0.0, -1.0]),
    )
    assert metrics["teacher_kl/dataset_0"] == pytest.approx(2.0)
    assert metrics["teacher_kl/dataset_1"] == pytest.approx(2.0)


def test_config_and_dataset_config_validation(tmp_path):
    with pytest.raises(ConfigurationError, match="kl_penalty_coef"):
        DistillationDatasetConfig(
            dataset_builder=_DummyDatasetBuilder(),
            teacher_config=TeacherConfig(base_model="fake/t0"),
            groups_per_batch=1,
            kl_penalty_coef=-0.1,
        )

    with pytest.raises(ConfigurationError, match="kl_advantage_clip"):
        Config(
            learning_rate=1e-5,
            dataset_configs=[],
            model_name="fake/student",
            recipe_name="test_opd",
            max_tokens=16,
            log_path=str(tmp_path),
            kl_advantage_clip=0.0,
        )

    with pytest.raises(ConfigurationError, match="kl_penalty_coef"):
        Config(
            learning_rate=1e-5,
            dataset_configs=[],
            model_name="fake/student",
            recipe_name="test_opd",
            max_tokens=16,
            log_path=str(tmp_path),
            kl_penalty_coef=-1.0,
        )
