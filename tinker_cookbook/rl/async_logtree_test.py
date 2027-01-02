"""Per-step logtree transcripts written by async RL training."""

import asyncio
import json
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from tinker_cookbook.rl import train
from tinker_cookbook.rl.types import RLDataset, RLDatasetBuilder
from tinker_cookbook.stores import LocalStorage, TrainingRunStore
from tinker_cookbook.utils import logtree

NUM_STEPS = 4
GROUPS_PER_BATCH = 3


@dataclass
class _Loop:
    label: str
    filtered: bool = False

    def logging_tags(self) -> list[str]:
        return []


@dataclass
class _Group:
    label: str


class _Dataset(RLDataset):
    def __init__(self, groups_per_batch: int, is_filtered: Callable[[int, int], bool]):
        self.groups_per_batch = groups_per_batch
        self.is_filtered = is_filtered

    def get_batch(self, index: int) -> list[_Loop]:  # type: ignore[override]
        return [
            _Loop(f"b{index}g{i}", filtered=self.is_filtered(index, i))
            for i in range(self.groups_per_batch)
        ]

    def __len__(self) -> int:
        return NUM_STEPS


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_groups_to_log: int,
    stream: bool,
    groups_per_batch: int = GROUPS_PER_BATCH,
    is_filtered: Callable[[int, int], bool] = lambda batch, i: False,
) -> tuple[dict[int, list[str]], list[str], int]:
    """Run async training with fake rollouts and train steps.

    Returns the labels trained at each step, the labels of filtered groups,
    and how many rollouts were captured.
    """
    rng = random.Random(0)
    trained: dict[int, list[str]] = {}
    filtered: list[str] = []
    num_captures = 0
    capture_fragment = logtree.capture_fragment

    def counting_capture_fragment():
        nonlocal num_captures
        num_captures += 1
        return capture_fragment()

    async def rollout(sampling_client, rollout_loop: _Loop, **kwargs):
        with logtree.scope_header(f"Group Rollout {rollout_loop.label}"):
            await asyncio.sleep(rng.random() * 0.002)
            logtree.log_text(f"transcript-of-{rollout_loop.label}")
            await asyncio.sleep(rng.random() * 0.002)
        if rollout_loop.filtered:
            filtered.append(rollout_loop.label)
            return None
        return _Group(rollout_loop.label)

    async def train_step(config, i_batch, training_client, ckpt, kl, tok, loops, groups, **kw):
        trained[i_batch] = [g.label for g in groups]
        await asyncio.sleep(0)
        return MagicMock(), {}

    async def train_step_streaming(config, i_batch, queue, *args, **kwargs):
        groups: list[train.WrappedTrajectoryGroup] = []
        while len(groups) < groups_per_batch:
            item = await queue.get()
            if isinstance(item, train._Shutdown):
                queue.put_nowait(item)
                if not groups:
                    return None
                break
            if item is not None:
                groups.append(item)
        trained[i_batch] = [cast(_Group, g.trajectory_group).label for g in groups]
        return MagicMock(), {}, groups

    monkeypatch.setattr(
        train.checkpoint_utils,
        "save_checkpoint_async",
        AsyncMock(return_value={"sampler_path": "0", "state_path": "0"}),
    )
    monkeypatch.setattr(train, "do_group_rollout_and_filter_constant_reward", rollout)
    monkeypatch.setattr(train, "do_train_step_and_get_sampling_client", train_step)
    monkeypatch.setattr(
        train, "do_train_step_streaming_and_get_sampling_client", train_step_streaming
    )
    monkeypatch.setattr(train.logtree, "capture_fragment", counting_capture_fragment)
    monkeypatch.setattr(train, "compute_sampling_client_metrics", lambda *args: {})
    monkeypatch.setattr(train, "_maybe_export_rollout_summary_jsonl", lambda **kwargs: None)

    config = train.Config(
        learning_rate=1e-4,
        dataset_builder=MagicMock(spec=RLDatasetBuilder),
        model_name="test-model",
        recipe_name="test",
        max_tokens=16,
        log_path=str(tmp_path),
        num_groups_to_log=num_groups_to_log,
        stream_minibatch_config=(
            train.StreamMinibatchConfig(groups_per_batch=groups_per_batch, num_minibatches=1)
            if stream
            else None
        ),
        async_config=train.AsyncConfig(
            sampling_steps_ahead=2,
            groups_per_batch=groups_per_batch,
            inflight_weight_updates=False,
        ),
    )
    training_client = MagicMock()
    training_client.save_weights_and_get_sampling_client = AsyncMock(return_value=MagicMock())
    ml_logger = MagicMock()
    ml_logger.store = TrainingRunStore(LocalStorage(str(tmp_path)))
    asyncio.run(
        train.do_async_training(
            0,
            NUM_STEPS,
            NUM_STEPS,
            config,
            training_client,
            None,
            [],
            _Dataset(groups_per_batch, is_filtered),
            ml_logger,
            MagicMock(),
        )
    )
    return trained, filtered, num_captures


def _transcripts(tmp_path: Path, step: int) -> tuple[str, str]:
    iter_dir = tmp_path / f"iteration_{step:06d}"
    html = (iter_dir / "train.html").read_text()
    data = json.dumps(json.loads((iter_dir / "train_logtree.json").read_text()))
    return html, data


def _logged_labels(text: str, all_labels: list[str]) -> list[str]:
    return [
        label
        for label in all_labels
        if f"transcript-of-{label}<" in text or f'transcript-of-{label}"' in text
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_async_writes_per_step_transcripts(tmp_path, monkeypatch, stream):
    num_groups_to_log = 2
    trained, _, _ = _run(tmp_path, monkeypatch, num_groups_to_log=num_groups_to_log, stream=stream)
    assert sorted(trained) == list(range(NUM_STEPS))
    all_labels = [label for labels in trained.values() for label in labels]
    num_logged = 0
    for step, labels in trained.items():
        html, data = _transcripts(tmp_path, step)
        logged = _logged_labels(html, all_labels)
        assert f"RL Iteration {step}" in html
        # Only groups this step trained, at most num_groups_to_log of them.
        assert 0 < len(logged) <= num_groups_to_log
        assert set(logged) <= set(labels)
        assert _logged_labels(data, all_labels) == logged
        # Fragments are attached in trained order.
        positions = [html.index(f"transcript-of-{label}<") for label in logged]
        assert sorted(positions) == [
            html.index(f"transcript-of-{label}<") for label in labels if label in logged
        ]
        num_logged += len(logged)
    # A step can train more captured groups than it logs.
    assert NUM_STEPS <= num_logged <= num_groups_to_log * NUM_STEPS


def test_async_without_logging_writes_no_transcripts(tmp_path, monkeypatch):
    trained, _, num_captures = _run(tmp_path, monkeypatch, num_groups_to_log=0, stream=False)
    assert num_captures == 0
    assert sorted(trained) == list(range(NUM_STEPS))
    assert not list(tmp_path.rglob("train.html"))
    assert not list(tmp_path.rglob("train_logtree.json"))


@pytest.mark.parametrize("stream", [False, True])
def test_filtered_groups_do_not_leak_into_transcripts(tmp_path, monkeypatch, stream):
    trained, filtered, _ = _run(
        tmp_path,
        monkeypatch,
        num_groups_to_log=GROUPS_PER_BATCH,
        stream=stream,
        is_filtered=lambda batch, i: (batch * GROUPS_PER_BATCH + i) % 4 == 0,
    )
    assert filtered
    for step in trained:
        html, data = _transcripts(tmp_path, step)
        for label in filtered:
            assert f"transcript-of-{label}<" not in html
            assert f"transcript-of-{label}" not in data


@pytest.mark.parametrize("stream", [False, True])
def test_capture_is_bounded_by_num_groups_to_log(tmp_path, monkeypatch, stream):
    num_groups_to_log = 2
    trained, _, num_captures = _run(
        tmp_path,
        monkeypatch,
        num_groups_to_log=num_groups_to_log,
        stream=stream,
        groups_per_batch=12,
    )
    assert sum(len(labels) for labels in trained.values()) == 12 * NUM_STEPS
    assert num_captures == num_groups_to_log * NUM_STEPS


@pytest.mark.parametrize("stream", [False, True])
def test_dropped_captured_group_returns_its_permit(tmp_path, monkeypatch, stream):
    # The first group dispatched in every window takes that window's only
    # permit and is filtered out. Without handing its permit on, no trained
    # group would ever be captured.
    trained, filtered, num_captures = _run(
        tmp_path,
        monkeypatch,
        num_groups_to_log=1,
        stream=stream,
        is_filtered=lambda batch, i: i == 0,
    )
    assert filtered
    all_labels_dispatched = filtered + [label for labels in trained.values() for label in labels]
    num_windows = math.ceil(len(all_labels_dispatched) / GROUPS_PER_BATCH)
    assert num_captures < 2 * num_windows
    all_labels = [label for labels in trained.values() for label in labels]
    num_logged = 0
    for step, labels in trained.items():
        path = tmp_path / f"iteration_{step:06d}" / "train.html"
        html = path.read_text() if path.exists() else ""
        logged = _logged_labels(html, all_labels)
        assert set(logged) <= set(labels)
        assert not any(f"transcript-of-{label}<" in html for label in filtered)
        num_logged += len(logged)
    assert num_logged > 0
