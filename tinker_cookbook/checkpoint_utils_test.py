"""Tests for checkpoint_utils path handling and renderer metadata."""

import asyncio
import json
import tempfile
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Self, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import tinker
from tinker.lib.public_interfaces.api_future import AwaitableConcurrentFuture
from tml_renderers import renderers

from tinker_cookbook import checkpoint_utils
from tinker_cookbook.checkpoint_utils import (
    CheckpointManager,
    CheckpointRecord,
    add_renderer_to_user_metadata,
    check_renderer_for_checkpoint,
    check_renderer_for_checkpoint_async,
    get_last_checkpoint,
    get_renderer_from_checkpoint,
    get_renderer_from_checkpoint_async,
    load_checkpoints_file,
    resolve_renderer,
    resolve_renderer_async,
)
from tinker_cookbook.exceptions import ConfigurationError


def _write_checkpoints_jsonl(log_dir: str, records: list[dict]) -> None:
    path = Path(log_dir) / "checkpoints.jsonl"
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_load_checkpoints_file_missing_dir():
    """load_checkpoints_file returns [] when the directory doesn't exist."""
    result = load_checkpoints_file("/tmp/nonexistent_dir_abc123")
    assert result == []


def test_load_checkpoints_file_missing_file():
    """load_checkpoints_file returns [] when checkpoints.jsonl is absent."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = load_checkpoints_file(tmpdir)
        assert result == []


def test_load_checkpoints_file_reads_records():
    """load_checkpoints_file reads and deserializes checkpoint records."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_checkpoints_jsonl(
            tmpdir,
            [
                {"name": "000005", "batch": 5, "state_path": "tinker://state/5"},
                {"name": "000010", "batch": 10, "state_path": "tinker://state/10"},
            ],
        )
        result = load_checkpoints_file(tmpdir)
        assert len(result) == 2
        assert isinstance(result[0], CheckpointRecord)
        assert result[0].name == "000005"
        assert result[1].batch == 10


def test_get_last_checkpoint_returns_last():
    """get_last_checkpoint returns the last record with the required key."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_checkpoints_jsonl(
            tmpdir,
            [
                {"name": "000005", "batch": 5, "state_path": "tinker://state/5"},
                {"name": "000010", "batch": 10, "sampler_path": "tinker://sampler/10"},
                {"name": "000015", "batch": 15, "state_path": "tinker://state/15"},
            ],
        )
        result = get_last_checkpoint(tmpdir, required_key="state_path")
        assert result is not None
        assert result.name == "000015"


def test_get_last_checkpoint_returns_none_when_empty():
    """get_last_checkpoint returns None when no checkpoints exist."""
    with tempfile.TemporaryDirectory() as tmpdir:
        result = get_last_checkpoint(tmpdir)
        assert result is None


def test_get_last_checkpoint_returns_none_when_key_missing():
    """get_last_checkpoint returns None when no record has the required key."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_checkpoints_jsonl(
            tmpdir,
            [{"name": "000005", "batch": 5, "sampler_path": "tinker://sampler/5"}],
        )
        result = get_last_checkpoint(tmpdir, required_key="state_path")
        assert result is None


def test_load_checkpoints_file_without_batch():
    """Entries without 'batch' should deserialize without error (backward compat)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        _write_checkpoints_jsonl(
            tmpdir,
            [
                {"name": "000000", "step": 0},
                {"name": "000010", "step": 10, "state_path": "tinker://state/10"},
            ],
        )
        result = load_checkpoints_file(tmpdir)
        assert len(result) == 2
        assert result[0].batch is None
        assert result[0].extra["step"] == 0
        assert result[1].state_path == "tinker://state/10"


def test_checkpoint_record_extra_round_trips():
    """Unknown keys land in extra and survive to_dict/from_dict round-trip."""
    record = CheckpointRecord.from_dict(
        {"name": "000005", "batch": 5, "step": 5, "custom_key": "val"}
    )
    assert record.extra == {"step": 5, "custom_key": "val"}
    d = record.to_dict()
    assert d["step"] == 5
    assert d["custom_key"] == "val"
    restored = CheckpointRecord.from_dict(d)
    assert restored.extra == {"step": 5, "custom_key": "val"}


def test_checkpoint_record_name_only():
    """A minimal entry with only 'name' should deserialize (batch None)."""
    record = CheckpointRecord.from_dict({"name": "000000"})
    assert record.name == "000000"
    assert record.batch is None


def test_checkpoint_record_get_known_field():
    """get() returns known field values, including None for unset optional fields."""
    record = CheckpointRecord(name="test", batch=5, state_path="tinker://state/5")
    assert record.get("batch") == 5
    assert record.get("state_path") == "tinker://state/5"
    # Known fields always return the attribute value, even when None.
    # This distinguishes "field exists but is unset" from "key is unknown".
    assert record.get("epoch") is None
    assert record.get("epoch", -1) is None


def test_checkpoint_record_get_extra_field():
    """get() falls through to extra for unknown keys."""
    record = CheckpointRecord(name="test", extra={"step": 10, "custom": "val"})
    assert record.get("step") == 10
    assert record.get("custom") == "val"
    assert record.get("missing") is None
    assert record.get("missing", "default") == "default"


def test_checkpoint_record_has_extra_field():
    """has() works for both known fields and extra keys."""
    record = CheckpointRecord(name="test", batch=5, extra={"step": 10})
    assert record.has("batch")
    assert not record.has("epoch")
    assert record.has("step")
    assert not record.has("missing")


def test_checkpoint_record_extra_overlap_with_known_keys():
    """Known keys in extra are dropped defensively to prevent to_dict() conflicts."""
    record = CheckpointRecord(name="test", batch=5, extra={"batch": 99, "custom": "val"})
    # "batch" should be stripped from extra; the attribute value (5) wins
    assert record.batch == 5
    assert "batch" not in record.extra
    assert record.extra == {"custom": "val"}
    # to_dict() should have batch=5, not 99
    d = record.to_dict()
    assert d["batch"] == 5


# ---------------------------------------------------------------------------
# CheckpointManager tests
# ---------------------------------------------------------------------------


class TestCheckpointManagerShouldSave:
    """Tests for _should_save_rolling logic."""

    def _make_mgr(self, rolling_save_every: int = 1, save_every: int = 0) -> CheckpointManager:
        return CheckpointManager(
            training_client=MagicMock(),
            service_client=MagicMock(),
            log_path="/tmp/unused",
            rolling_save_every=rolling_save_every,
            save_every=save_every,
        )

    def test_disabled_when_zero(self):
        mgr = self._make_mgr(rolling_save_every=0)
        assert not mgr._should_save_rolling(1)
        assert not mgr._should_save_rolling(5)

    def test_skips_step_zero(self):
        mgr = self._make_mgr(rolling_save_every=1)
        assert not mgr._should_save_rolling(0)

    def test_saves_on_cadence(self):
        mgr = self._make_mgr(rolling_save_every=3)
        assert not mgr._should_save_rolling(1)
        assert not mgr._should_save_rolling(2)
        assert mgr._should_save_rolling(3)
        assert not mgr._should_save_rolling(4)
        assert not mgr._should_save_rolling(5)
        assert mgr._should_save_rolling(6)

    def test_saves_every_step(self):
        mgr = self._make_mgr(rolling_save_every=1)
        assert mgr._should_save_rolling(1)
        assert mgr._should_save_rolling(2)
        assert mgr._should_save_rolling(3)

    def test_skips_when_periodic_fires(self):
        mgr = self._make_mgr(rolling_save_every=1, save_every=5)
        assert mgr._should_save_rolling(1)
        assert mgr._should_save_rolling(4)
        assert not mgr._should_save_rolling(5)  # periodic fires here
        assert mgr._should_save_rolling(6)
        assert not mgr._should_save_rolling(10)  # periodic fires here

    def test_skips_when_periodic_fires_same_cadence(self):
        """Rolling and periodic on same cadence means rolling never fires."""
        mgr = self._make_mgr(rolling_save_every=5, save_every=5)
        assert not mgr._should_save_rolling(5)
        assert not mgr._should_save_rolling(10)


class TestCheckpointManagerShouldSavePeriodic:
    """Tests for should_save_periodic logic."""

    def _make_mgr(self, save_every: int = 5) -> CheckpointManager:
        return CheckpointManager(
            training_client=MagicMock(),
            service_client=MagicMock(),
            log_path="/tmp/unused",
            save_every=save_every,
        )

    def test_disabled_when_zero(self):
        mgr = self._make_mgr(save_every=0)
        assert not mgr.should_save_periodic(1)
        assert not mgr.should_save_periodic(5)

    def test_skips_step_zero(self):
        mgr = self._make_mgr(save_every=5)
        assert not mgr.should_save_periodic(0)

    def test_saves_on_cadence(self):
        mgr = self._make_mgr(save_every=5)
        assert not mgr.should_save_periodic(1)
        assert not mgr.should_save_periodic(4)
        assert mgr.should_save_periodic(5)
        assert not mgr.should_save_periodic(6)
        assert mgr.should_save_periodic(10)

    def test_saves_every_step(self):
        mgr = self._make_mgr(save_every=1)
        assert mgr.should_save_periodic(1)
        assert mgr.should_save_periodic(2)
        assert mgr.should_save_periodic(3)


class TestCheckpointManagerCadences:
    """Tests for token- and seconds-based cadence support in should_save_periodic."""

    def _make_mgr(
        self,
        save_every: int = 0,
        save_every_tokens: int = 0,
        save_every_seconds: float = 0.0,
    ) -> CheckpointManager:
        return CheckpointManager(
            training_client=MagicMock(),
            service_client=MagicMock(),
            log_path="/tmp/unused",
            save_every=save_every,
            save_every_tokens=save_every_tokens,
            save_every_seconds=save_every_seconds,
        )

    def test_token_cadence_fires_on_threshold_crossing(self):
        """Token cadence fires when (elapsed_tokens - last_saved_tokens) >= threshold."""
        mgr = self._make_mgr(save_every_tokens=1_000_000)
        assert not mgr.should_save_periodic(1, elapsed_tokens=999_999)
        assert mgr.should_save_periodic(1, elapsed_tokens=1_000_000)
        assert mgr.should_save_periodic(1, elapsed_tokens=1_500_000)

    def test_token_cadence_resets_after_save(self):
        """After a save, last_saved_tokens advances → next save needs another full delta."""
        mgr = self._make_mgr(save_every_tokens=1_000_000)
        # Token threshold reached → fires.
        assert mgr.should_save_periodic(1, elapsed_tokens=1_000_000)
        # Simulate post-save bookkeeping (what maybe_save_async does internally).
        mgr._last_saved_tokens = 1_000_000
        # Another 999_999 tokens isn't enough.
        assert not mgr.should_save_periodic(2, elapsed_tokens=1_999_999)
        # 1M past last save → fires again.
        assert mgr.should_save_periodic(2, elapsed_tokens=2_000_000)

    def test_token_cadence_resume_anchor(self):
        """restore_last_saved_tokens shifts the cadence anchor to match the loaded value."""
        mgr = self._make_mgr(save_every_tokens=1_000_000)
        mgr.restore_last_saved_tokens(5_000_000)
        # delta = 5_000_500 - 5_000_000 = 500 < threshold
        assert not mgr.should_save_periodic(1, elapsed_tokens=5_000_500)
        # delta = 6_000_000 - 5_000_000 = 1M ≥ threshold
        assert mgr.should_save_periodic(1, elapsed_tokens=6_000_000)

    def test_seconds_cadence_fires(self):
        """Seconds cadence fires when (now - last_saved_wall_time) >= threshold."""
        mgr = self._make_mgr(save_every_seconds=0.05)
        # Just constructed; wall_time was set to now → not yet 50ms past.
        assert not mgr.should_save_periodic(1)
        time.sleep(0.06)
        assert mgr.should_save_periodic(1)


def _make_save_state_mock(paths: list[str]) -> MagicMock:
    """Create a save_state mock that returns different paths on each call."""
    call_idx = 0

    def _save_state(
        name: str, ttl_seconds: int | None = None
    ) -> AwaitableConcurrentFuture[MagicMock]:
        nonlocal call_idx
        path = paths[call_idx % len(paths)]
        call_idx += 1
        future: Future[MagicMock] = Future()
        future.set_result(MagicMock(path=path))
        return AwaitableConcurrentFuture(future)

    return MagicMock(side_effect=_save_state)


@pytest.mark.asyncio
async def test_maybe_save_async_saves_and_deletes():
    """Verify rolling checkpoint is saved with correct params, and old one is deleted."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        mock_service_client = MagicMock()
        mock_rest_client = MagicMock()
        mock_service_client.create_rest_client.return_value = mock_rest_client
        mock_rest_client.delete_checkpoint_from_tinker_path = AsyncMock()

        mock_training_client.save_state = _make_save_state_mock(
            ["tinker://run/state/000001", "tinker://run/state/000002", "tinker://run/state/000003"]
        )

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=mock_service_client,
            log_path=tmpdir,
            rolling_save_every=1,
            save_every=10,
            rolling_ttl_seconds=3600,
        )

        # Step 1: fire rolling save
        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        # Task is pending; resolve it by calling again at step 2
        await mgr.maybe_save_async(step=2, loop_state={"batch": 2})

        # After step 2, the step-1 save should have completed
        # and no delete (first rolling checkpoint, no prev)
        mock_rest_client.delete_checkpoint_from_tinker_path.assert_not_called()

        # Now resolve step 2 by calling step 3
        await mgr.maybe_save_async(step=3, loop_state={"batch": 3})

        # Step 2's save completed → delete step 1's checkpoint
        mock_rest_client.delete_checkpoint_from_tinker_path.assert_called_once_with(
            "tinker://run/state/000001"
        )

        # Verify checkpoints.jsonl was written
        ckpts = [
            CheckpointRecord.from_dict(json.loads(line))
            for line in (Path(tmpdir) / "checkpoints.jsonl").read_text().strip().split("\n")
        ]
        assert len(ckpts) >= 2
        assert all(c.extra.get("rolling") is True for c in ckpts)
        assert all(c.sampler_path is None for c in ckpts)  # no sampler export


@pytest.mark.asyncio
async def test_maybe_save_async_skips_when_disabled():
    """No save should happen when rolling_save_every=0."""
    mock_training_client = MagicMock()
    mock_training_client.save_state = AsyncMock()

    mgr = CheckpointManager(
        training_client=mock_training_client,
        service_client=MagicMock(),
        log_path="/tmp/unused",
        rolling_save_every=0,
    )

    await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
    await mgr.maybe_save_async(step=2, loop_state={"batch": 2})
    mock_training_client.save_state.assert_not_called()


@pytest.mark.asyncio
async def test_finalize_deletes_last_rolling_checkpoint():
    """finalize_async should delete the last rolling checkpoint."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        mock_service_client = MagicMock()
        mock_rest_client = MagicMock()
        mock_service_client.create_rest_client.return_value = mock_rest_client
        mock_rest_client.delete_checkpoint_from_tinker_path = AsyncMock()

        mock_training_client.save_state = _make_save_state_mock(["tinker://run/state/000001"])

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=mock_service_client,
            log_path=tmpdir,
            rolling_save_every=1,
        )

        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        await mgr.finalize_async()

        # Should delete the step-1 checkpoint (the only/last one)
        mock_rest_client.delete_checkpoint_from_tinker_path.assert_called_once_with(
            "tinker://run/state/000001"
        )
        # After finalize, _prev_state_path should be None
        assert mgr._prev_state_path is None


@pytest.mark.asyncio
async def test_save_failure_is_swallowed():
    """A failed rolling save should be logged but not raise."""
    mock_training_client = MagicMock()
    mock_training_client.save_state = MagicMock(side_effect=RuntimeError("server error"))

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            rolling_save_every=1,
        )

        # Should not raise
        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        # Resolve the failed task
        await mgr.maybe_save_async(step=2, loop_state={"batch": 2})


@pytest.mark.asyncio
async def test_rolling_save_is_submitted_before_returning():
    """save_state is submitted before maybe_save_rolling_async returns; recording waits."""
    with tempfile.TemporaryDirectory() as tmpdir:
        requests: list[str] = []
        save_futures: list[Future[MagicMock]] = []

        def _save_state(
            name: str, ttl_seconds: int | None = None
        ) -> AwaitableConcurrentFuture[MagicMock]:
            requests.append(f"save_state:{name}")
            future: Future[MagicMock] = Future()
            save_futures.append(future)
            return AwaitableConcurrentFuture(future)

        mock_training_client = MagicMock()
        mock_training_client.save_state = MagicMock(side_effect=_save_state)
        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            rolling_save_every=1,
        )
        checkpoints_file = Path(tmpdir) / "checkpoints.jsonl"

        loop_state = {"batch": 1}
        await mgr.maybe_save_rolling_async(step=1, loop_state=loop_state)
        # The caller's next training request, submitted without yielding.
        requests.append("forward_backward")
        assert requests == ["save_state:000001", "forward_backward"]

        # Nothing is recorded until the save finishes, and later changes to the
        # caller's loop_state are not recorded.
        loop_state["batch"] = 2
        await asyncio.sleep(0)
        assert mgr._pending_rolling_task is not None
        assert not mgr._pending_rolling_task.done()
        assert not checkpoints_file.exists()

        save_futures[0].set_result(MagicMock(path="tinker://run/state/000001"))
        await mgr._pending_rolling_task
        assert [json.loads(line) for line in checkpoints_file.read_text().splitlines()] == [
            {
                "name": "000001",
                "batch": 1,
                "state_path": "tinker://run/state/000001",
                "rolling": True,
            }
        ]


@pytest.mark.asyncio
async def test_delete_failure_is_swallowed():
    """A failed delete should be logged but not raise."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        mock_service_client = MagicMock()
        mock_rest_client = MagicMock()
        mock_service_client.create_rest_client.return_value = mock_rest_client
        mock_rest_client.delete_checkpoint_from_tinker_path = AsyncMock(
            side_effect=RuntimeError("delete failed")
        )

        mock_training_client.save_state = _make_save_state_mock(
            ["tinker://run/state/000001", "tinker://run/state/000002", "tinker://run/state/000003"]
        )

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=mock_service_client,
            log_path=tmpdir,
            rolling_save_every=1,
        )

        # Save at step 1
        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        # Resolve step 1, save at step 2 — delete of step 1 will fail
        await mgr.maybe_save_async(step=2, loop_state={"batch": 2})
        # Resolve step 2 (triggers delete of step 1, which fails)
        await mgr.maybe_save_async(step=3, loop_state={"batch": 3})

        # Should not raise — delete failure is swallowed
        assert mock_rest_client.delete_checkpoint_from_tinker_path.called


# ---------------------------------------------------------------------------
# Async periodic saves tests
# ---------------------------------------------------------------------------


def _make_both_save_mocks(
    state_paths: list[str], sampler_paths: list[str]
) -> tuple[MagicMock, MagicMock]:
    """Create mocks for save_state and save_weights_for_sampler."""
    return _make_save_state_mock(state_paths), _make_save_state_mock(sampler_paths)


@pytest.mark.asyncio
async def test_async_periodic_saves_fire_and_forget():
    """Periodic saves should run as background tasks when async_periodic_saves=True."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        state_mock, sampler_mock = _make_both_save_mocks(
            ["tinker://run/state/000005"], ["tinker://run/sampler/000005"]
        )
        mock_training_client.save_state = state_mock
        mock_training_client.save_weights_for_sampler = sampler_mock

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=5,
            async_periodic_saves=True,
        )

        # Steps 1-4: no periodic save
        for step in range(1, 5):
            result = await mgr.maybe_save_async(step=step, loop_state={"batch": step})
            assert result is None
            mock_training_client.save_state.assert_not_called()

        # Step 5: triggers periodic save, but async — returns None immediately
        result = await mgr.maybe_save_async(step=5, loop_state={"batch": 5})
        assert result is None  # async mode returns None
        assert mgr._pending_periodic_task is not None

        # Resolve by calling finalize
        await mgr.finalize_async()
        assert mgr._pending_periodic_task is None

        # Verify checkpoints.jsonl was written with both state and sampler paths
        ckpts = [
            CheckpointRecord.from_dict(json.loads(line))
            for line in (Path(tmpdir) / "checkpoints.jsonl").read_text().strip().split("\n")
        ]
        assert len(ckpts) == 1
        assert ckpts[0].state_path == "tinker://run/state/000005"
        assert ckpts[0].sampler_path == "tinker://run/sampler/000005"


@pytest.mark.asyncio
async def test_async_periodic_save_is_submitted_before_returning():
    """Both saves are submitted before maybe_save_async returns; recording waits."""
    with tempfile.TemporaryDirectory() as tmpdir:
        requests: list[str] = []
        save_futures: list[Future[MagicMock]] = []

        def _save(kind: str):
            def _submit(
                name: str, ttl_seconds: int | None = None
            ) -> AwaitableConcurrentFuture[MagicMock]:
                requests.append(f"{kind}:{name}")
                future: Future[MagicMock] = Future()
                save_futures.append(future)
                return AwaitableConcurrentFuture(future)

            return MagicMock(side_effect=_submit)

        mock_training_client = MagicMock()
        mock_training_client.save_state = _save("save_state")
        mock_training_client.save_weights_for_sampler = _save("save_weights_for_sampler")
        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=1,
            async_periodic_saves=True,
        )

        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        # The caller's next training request, submitted without yielding.
        requests.append("forward_backward")
        assert requests == [
            "save_state:000001",
            "save_weights_for_sampler:000001",
            "forward_backward",
        ]
        assert not (Path(tmpdir) / "checkpoints.jsonl").exists()

        for kind, future in zip(("state", "sampler"), save_futures):
            future.set_result(MagicMock(path=f"tinker://run/{kind}/000001"))
        await mgr.finalize_async()
        [record] = load_checkpoints_file(tmpdir)
        assert record.state_path == "tinker://run/state/000001"
        assert record.sampler_path == "tinker://run/sampler/000001"


@pytest.mark.asyncio
async def test_async_periodic_saves_resolves_before_next():
    """A pending async periodic save should resolve before the next one fires."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        state_mock, sampler_mock = _make_both_save_mocks(
            ["tinker://run/state/000005", "tinker://run/state/000010"],
            ["tinker://run/sampler/000005", "tinker://run/sampler/000010"],
        )
        mock_training_client.save_state = state_mock
        mock_training_client.save_weights_for_sampler = sampler_mock

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=5,
            async_periodic_saves=True,
        )

        # Step 5: fires first periodic save
        await mgr.maybe_save_async(step=5, loop_state={"batch": 5})
        assert mgr._pending_periodic_task is not None

        # Step 10: should resolve step 5 first, then fire step 10
        await mgr.maybe_save_async(step=10, loop_state={"batch": 10})
        # step 5 resolved, step 10 is now pending
        assert mgr._pending_periodic_task is not None

        await mgr.finalize_async()

        ckpts = [
            CheckpointRecord.from_dict(json.loads(line))
            for line in (Path(tmpdir) / "checkpoints.jsonl").read_text().strip().split("\n")
        ]
        assert len(ckpts) == 2
        assert ckpts[0].name == "000005"
        assert ckpts[1].name == "000010"


@pytest.mark.asyncio
async def test_async_periodic_save_final_ordering():
    """Final checkpoint record should always appear after any pending periodic save."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        state_mock, sampler_mock = _make_both_save_mocks(
            ["tinker://run/state/000005", "tinker://run/state/final"],
            ["tinker://run/sampler/000005", "tinker://run/sampler/final"],
        )
        mock_training_client.save_state = state_mock
        mock_training_client.save_weights_for_sampler = sampler_mock

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=5,
            async_periodic_saves=True,
        )

        # Fire a background periodic save at step 5
        await mgr.maybe_save_async(step=5, loop_state={"batch": 5})
        assert mgr._pending_periodic_task is not None

        # save_final_async should drain the pending periodic save first
        await mgr.save_final_async(loop_state={"epoch": 1, "batch": 0})

        ckpts = [
            CheckpointRecord.from_dict(json.loads(line))
            for line in (Path(tmpdir) / "checkpoints.jsonl").read_text().strip().split("\n")
        ]
        assert len(ckpts) == 2
        assert ckpts[0].name == "000005"
        assert ckpts[1].name == "final"


@pytest.mark.asyncio
async def test_final_checkpoint_follows_pending_rolling_save():
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        mock_service_client = MagicMock()
        mock_rest_client = MagicMock()
        mock_service_client.create_rest_client.return_value = mock_rest_client
        mock_rest_client.delete_checkpoint_from_tinker_path = AsyncMock()

        def save_state(
            name: str, ttl_seconds: int | None = None
        ) -> AwaitableConcurrentFuture[MagicMock]:
            future: Future[MagicMock] = Future()
            future.set_result(MagicMock(path=f"tinker://run/state/{name}"))
            return AwaitableConcurrentFuture(future)

        mock_training_client.save_state = MagicMock(side_effect=save_state)
        mock_training_client.save_weights_for_sampler = _make_save_state_mock(
            ["tinker://run/sampler/final"]
        )
        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=mock_service_client,
            log_path=tmpdir,
            rolling_save_every=1,
        )

        await mgr.maybe_save_async(step=1, loop_state={"batch": 1})
        assert mgr._pending_rolling_task is not None
        await mgr.save_final_async(loop_state={"epoch": 1, "batch": 0})

        checkpoints = load_checkpoints_file(tmpdir)
        assert [checkpoint.name for checkpoint in checkpoints] == ["000001", "final"]
        last = get_last_checkpoint(tmpdir)
        assert last is not None
        assert last.state_path == "tinker://run/state/final"
        mock_rest_client.delete_checkpoint_from_tinker_path.assert_called_once_with(
            "tinker://run/state/000001"
        )
        assert mgr._pending_rolling_task is None


@pytest.mark.asyncio
async def test_async_periodic_save_failure_is_swallowed():
    """A failed async periodic save should be logged but not raise."""
    mock_training_client = MagicMock()
    mock_training_client.save_state = MagicMock(side_effect=RuntimeError("server error"))

    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=5,
            async_periodic_saves=True,
        )

        # Step 5: fires periodic save that will fail
        await mgr.maybe_save_async(step=5, loop_state={"batch": 5})

        # Finalize should not raise
        await mgr.finalize_async()


@pytest.mark.asyncio
async def test_sync_periodic_saves_still_work():
    """With async_periodic_saves=False (default), saves block and return paths."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mock_training_client = MagicMock()
        state_mock, sampler_mock = _make_both_save_mocks(
            ["tinker://run/state/000005"], ["tinker://run/sampler/000005"]
        )
        mock_training_client.save_state = state_mock
        mock_training_client.save_weights_for_sampler = sampler_mock

        mgr = CheckpointManager(
            training_client=mock_training_client,
            service_client=MagicMock(),
            log_path=tmpdir,
            save_every=5,
            async_periodic_saves=False,
        )

        result = await mgr.maybe_save_async(step=5, loop_state={"batch": 5})
        assert result is not None
        assert result["state_path"] == "tinker://run/state/000005"
        assert result["sampler_path"] == "tinker://run/sampler/000005"
        assert mgr._pending_periodic_task is None


class _TrainingRunLookup:
    """Answers the training-run lookup with fixed user metadata."""

    def __init__(self, user_metadata: dict[str, str]):
        self.user_metadata = user_metadata

    def create_rest_client(self) -> Self:
        return self

    def get_training_run_by_tinker_path(self, path: str) -> AwaitableConcurrentFuture:
        future: Future[SimpleNamespace] = Future()
        future.set_result(SimpleNamespace(user_metadata=self.user_metadata))
        return AwaitableConcurrentFuture(future)


def _service_client(user_metadata: dict[str, str]) -> tinker.ServiceClient:
    return cast(tinker.ServiceClient, _TrainingRunLookup(user_metadata))


def test_stored_renderer_rebuilds_an_equal_renderer():
    renderer = renderers.Inkling2()
    metadata: dict[str, str] = {}
    add_renderer_to_user_metadata(metadata, renderer)
    client = _service_client(metadata)

    assert get_renderer_from_checkpoint(client, "tinker://run/state") == renderer
    assert asyncio.run(get_renderer_from_checkpoint_async(client, "tinker://run/state")) == renderer


_OLD_NAME_METADATA = {checkpoint_utils._OLD_RENDERER_NAME_METADATA_KEY: "qwen3_5"}


def test_resolve_renderer_rejects_old_name_metadata(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        checkpoint_utils.tinker,
        "ServiceClient",
        lambda base_url: _service_client(_OLD_NAME_METADATA),
    )

    with pytest.raises(ConfigurationError, match=r"'qwen3_5'.*Pass renderer="):
        resolve_renderer(
            model_name="Qwen/Qwen3.5-9B", renderer=None, load_checkpoint_path="tinker://run/state"
        )
    with pytest.raises(ConfigurationError, match="Pass renderer="):
        asyncio.run(
            resolve_renderer_async(
                model_name="Qwen/Qwen3.5-9B",
                renderer=None,
                load_checkpoint_path="tinker://run/state",
            )
        )
    explicit = renderers.Qwen35.disable_thinking()
    assert (
        resolve_renderer(
            model_name="Qwen/Qwen3.5-9B",
            renderer=explicit,
            load_checkpoint_path="tinker://run/state",
        )
        is explicit
    )


def test_renderer_check_skips_old_name_metadata(caplog: pytest.LogCaptureFixture):
    client = _service_client(_OLD_NAME_METADATA)
    with caplog.at_level("INFO", logger=checkpoint_utils.logger.name):
        check_renderer_for_checkpoint(client, "tinker://run/state", renderers.Qwen35())
        asyncio.run(
            check_renderer_for_checkpoint_async(client, "tinker://run/state", renderers.Qwen35())
        )
    assert [r.levelname for r in caplog.records] == ["INFO", "INFO"]
    assert get_renderer_from_checkpoint(client, "tinker://run/state") is None


def test_resolve_renderer_rejects_a_stored_renderer_for_another_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
):
    metadata: dict[str, str] = {}
    add_renderer_to_user_metadata(metadata, renderers.Qwen35())
    monkeypatch.setattr(
        checkpoint_utils.tinker, "ServiceClient", lambda base_url: _service_client(metadata)
    )

    with pytest.raises(ConfigurationError, match="tokenizer"):
        resolve_renderer(
            model_name="thinkingmachines/Inkling-2-Mini",
            renderer=None,
            load_checkpoint_path="tinker://run/state",
        )


@pytest.mark.parametrize(
    ("metadata_renderer", "expected"),
    [
        (renderers.Qwen35.disable_thinking(), renderers.Qwen35.disable_thinking()),
        (None, renderers.Qwen35()),
    ],
    ids=["stored", "no_metadata"],
)
def test_resolve_renderer_prefers_the_checkpoint_to_the_default(
    metadata_renderer: renderers.Qwen35 | None,
    expected: renderers.Qwen35,
    monkeypatch: pytest.MonkeyPatch,
):
    metadata: dict[str, str] = {}
    if metadata_renderer is not None:
        add_renderer_to_user_metadata(metadata, metadata_renderer)
    monkeypatch.setattr(
        checkpoint_utils.tinker, "ServiceClient", lambda base_url: _service_client(metadata)
    )
    model = "Qwen/Qwen3.5-9B"
    path = "tinker://run/state"

    assert resolve_renderer(model_name=model, renderer=None, load_checkpoint_path=path) == expected
    assert (
        asyncio.run(
            resolve_renderer_async(model_name=model, renderer=None, load_checkpoint_path=path)
        )
        == expected
    )
    assert (
        resolve_renderer(model_name=model, renderer=None, load_checkpoint_path=None)
        == renderers.Qwen35()
    )


def test_renderer_check_warns_only_on_a_different_renderer(caplog: pytest.LogCaptureFixture):
    metadata: dict[str, str] = {}
    add_renderer_to_user_metadata(metadata, renderers.Qwen35.disable_thinking())
    client = _service_client(metadata)

    with caplog.at_level("INFO", logger=checkpoint_utils.logger.name):
        check_renderer_for_checkpoint(
            client, "tinker://run/state", renderers.Qwen35.disable_thinking()
        )
        asyncio.run(
            check_renderer_for_checkpoint_async(
                client, "tinker://run/state", renderers.Qwen35.disable_thinking()
            )
        )
    assert caplog.records == []

    for check in (
        lambda: check_renderer_for_checkpoint(client, "tinker://run/state", renderers.Qwen35()),
        lambda: asyncio.run(
            check_renderer_for_checkpoint_async(client, "tinker://run/state", renderers.Qwen35())
        ),
    ):
        caplog.clear()
        with caplog.at_level("INFO", logger=checkpoint_utils.logger.name):
            check()
        assert [r.levelname for r in caplog.records] == ["WARNING"]


@pytest.mark.parametrize(
    "config",
    [
        "{not json",
        json.dumps({"renderer": "NoSuchRenderer"}),
        json.dumps({"renderer": "Qwen35", "no_such_argument": 1}),
        json.dumps({"effort": 0.9}),
        json.dumps(["Qwen35"]),
    ],
)
def test_unreadable_renderer_config(
    config: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    metadata = {checkpoint_utils.RENDERER_CONFIG_METADATA_KEY: config}
    client = _service_client(metadata)
    monkeypatch.setattr(checkpoint_utils.tinker, "ServiceClient", lambda base_url: client)

    with caplog.at_level("INFO", logger=checkpoint_utils.logger.name):
        check_renderer_for_checkpoint(client, "tinker://run/state", renderers.Qwen35())
    assert [r.levelname for r in caplog.records] == ["WARNING"]
    assert get_renderer_from_checkpoint(client, "tinker://run/state") is None
    with pytest.raises(ConfigurationError, match=r"tinker://run/state.*Pass renderer="):
        resolve_renderer(
            model_name="Qwen/Qwen3.5-9B", renderer=None, load_checkpoint_path="tinker://run/state"
        )
    with pytest.raises(ConfigurationError, match="Pass renderer="):
        asyncio.run(
            resolve_renderer_async(
                model_name="Qwen/Qwen3.5-9B",
                renderer=None,
                load_checkpoint_path="tinker://run/state",
            )
        )


def test_resolve_renderer_uses_the_stored_renderer_for_a_model_with_no_default(
    monkeypatch: pytest.MonkeyPatch,
):
    metadata: dict[str, str] = {}
    add_renderer_to_user_metadata(metadata, renderers.Qwen35.disable_thinking())
    monkeypatch.setattr(
        checkpoint_utils.tinker, "ServiceClient", lambda base_url: _service_client(metadata)
    )

    assert (
        resolve_renderer(
            model_name="example/unknown-model",
            renderer=None,
            load_checkpoint_path="tinker://run/state",
        )
        == renderers.Qwen35.disable_thinking()
    )
