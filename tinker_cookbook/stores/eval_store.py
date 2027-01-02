"""EvalStore — manages evaluation runs across checkpoints.

All file I/O goes through the ``Storage`` protocol, supporting
local and cloud backends.

Storage layout::

    {prefix}/
      runs.jsonl                        # Append-only index
      runs/
        {run_id}/
          metadata.json                 # RunMetadata
          {benchmark}/
            result.json                 # BenchmarkResult
            trajectories.jsonl          # StoredTrajectory per line
"""

from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import logging
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tinker_cookbook.stores.storage import Storage, storage_join

if TYPE_CHECKING:
    from tinker_cookbook.eval.benchmarks._types import BenchmarkResult, StoredTrajectory


def _get_eval_types() -> tuple[type, type]:
    """Lazy import to break circular: stores.eval_store → eval._types → eval.__init__ → stores.eval_store."""
    import tinker_cookbook.eval.benchmarks._types as t

    return t.BenchmarkResult, t.StoredTrajectory


logger = logging.getLogger(__name__)


def _iter_jsonl_bytes(data: bytes, path: str) -> Iterator[dict[str, Any]]:
    """Stream parsed JSON object records line-by-line without decoding the full buffer upfront."""
    loads = json.loads
    for raw_line in io.BytesIO(data):
        line = raw_line.strip()
        if not line:
            continue
        try:
            parsed = loads(line)
        except UnicodeDecodeError:
            try:
                parsed = loads(line.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed JSONL line in %s", path)
                continue
        except json.JSONDecodeError:
            logger.warning("Skipping malformed JSONL line in %s", path)
            continue
        if not isinstance(parsed, dict):
            logger.warning("Skipping non-object JSONL line (%s) in %s", type(parsed).__name__, path)
            continue
        yield parsed


@dataclass
class RunMetadata:
    """Metadata for a single evaluation run."""

    run_id: str
    model_name: str
    checkpoint_path: str | None
    checkpoint_name: str | None
    benchmarks: list[str]
    timestamp: str
    config: dict[str, Any] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunMetadata:
        """Deserialize from a dict, ignoring unknown fields for forward compatibility."""
        return cls(**{k: v for k, v in d.items() if k in _RUN_METADATA_FIELDS})


_RUN_METADATA_FIELDS: frozenset[str] = frozenset(f.name for f in dataclasses.fields(RunMetadata))


class EvalStore:
    """Manages evaluation runs across checkpoints.

    All file I/O goes through the ``Storage`` protocol, making this
    backend-agnostic (local disk, S3, GCS).

    Pickle-serializable when freshly constructed.
    """

    def __init__(self, storage_or_path: Storage | str | Path, prefix: str = "") -> None:
        if isinstance(storage_or_path, (str, Path)):
            # Backward compat: EvalStore("/path/to/eval_store")
            from tinker_cookbook.stores.storage import LocalStorage

            self.storage: Storage = LocalStorage(Path(storage_or_path).expanduser())
            self.prefix = prefix
        else:
            self.storage = storage_or_path
            self.prefix = prefix

    def url(self, path: str = "") -> str:
        """Return a human-readable URI for a path within this eval store."""
        return self.storage.url(self._path(path))

    def _path(self, *parts: str) -> str:
        return storage_join(self.prefix, *parts)

    def _read_json(self, *parts: str) -> dict[str, Any] | None:
        try:
            data = self.storage.read(self._path(*parts))
            parsed = json.loads(data)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as e:
            logger.warning("Failed to read %s: %s", self._path(*parts), e)
            return None
        if not isinstance(parsed, dict):
            logger.warning(
                "Expected JSON object in %s, got %s", self._path(*parts), type(parsed).__name__
            )
            return None
        return parsed

    def _write_json(self, data: dict[str, Any], *parts: str) -> None:
        self.storage.write(self._path(*parts), json.dumps(data, indent=2).encode("utf-8"))

    def _append_jsonl(self, record: dict[str, Any], *parts: str) -> None:
        self.storage.append(self._path(*parts), (json.dumps(record) + "\n").encode("utf-8"))

    def _read_jsonl_bytes(self, *parts: str) -> bytes | None:
        try:
            return self.storage.read(self._path(*parts))
        except FileNotFoundError:
            return None
        except OSError as e:
            logger.warning("Failed to read %s: %s", self._path(*parts), e)
            return None

    def _read_jsonl(self, *parts: str) -> list[dict[str, Any]]:
        data = self._read_jsonl_bytes(*parts)
        if data is None:
            return []
        return list(_iter_jsonl_bytes(data, self._path(*parts)))

    # ── Run management ────────────────────────────────────────────────

    def create_run(
        self,
        model_name: str,
        benchmarks: list[str],
        checkpoint_path: str | None = None,
        checkpoint_name: str | None = None,
        config: dict | None = None,
        run_id: str | None = None,
    ) -> str:
        """Create a new evaluation run and return its run_id."""
        if run_id is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ckpt_label = checkpoint_name or "base"
            short_id = uuid.uuid4().hex[:6]
            run_id = f"{ckpt_label}_{ts}_{short_id}"

        metadata = RunMetadata(
            run_id=run_id,
            model_name=model_name,
            checkpoint_path=checkpoint_path,
            checkpoint_name=checkpoint_name,
            benchmarks=benchmarks,
            config=config or {},
            timestamp=datetime.now().isoformat(),
        )

        self._write_json(metadata.to_dict(), "runs", run_id, "metadata.json")
        self._append_jsonl(
            {
                "run_id": run_id,
                "timestamp": metadata.timestamp,
                "model": model_name,
                "checkpoint": checkpoint_name,
            },
            "runs.jsonl",
        )

        logger.info("Created eval run: %s", run_id)
        return run_id

    def run_dir(self, run_id: str) -> str:
        """Return filesystem path for backward compat with BenchmarkConfig.save_dir.

        Only works with LocalStorage (returns a local path string).
        For cloud backends, use ``url()`` on the storage directly.
        """
        if not hasattr(self.storage, "root"):
            raise RuntimeError(
                "run_dir() only works with LocalStorage. "
                f"Use storage.url() instead: {self.storage.url(self._path('runs', run_id))}"
            )
        root = getattr(self.storage, "root")  # noqa: B009
        return str(root / self._path("runs", run_id))

    def finalize_run(self, run_id: str) -> RunMetadata:
        """Collect scores from benchmark results and update metadata."""
        meta_dict = self._read_json("runs", run_id, "metadata.json")
        if meta_dict is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        metadata = RunMetadata.from_dict(meta_dict)

        for benchmark in metadata.benchmarks:
            result_dict = self._read_json("runs", run_id, benchmark, "result.json")
            if result_dict:
                metadata.scores[benchmark] = result_dict.get("score", 0.0)

        self._write_json(metadata.to_dict(), "runs", run_id, "metadata.json")
        logger.info("Finalized run %s: %s", run_id, metadata.scores)
        return metadata

    # ── Queries ───────────────────────────────────────────────────────

    def list_runs(self) -> list[RunMetadata]:
        """List all evaluation runs, most recent first."""
        runs = []
        for name in sorted(self.storage.list_dir(self._path("runs")), reverse=True):
            meta = self._read_json("runs", name, "metadata.json")
            if meta:
                try:
                    runs.append(RunMetadata.from_dict(meta))
                except (KeyError, TypeError, ValueError) as e:
                    logger.warning("Skipping run %s: %s", name, e)
        return runs

    def read_run(self, run_id: str) -> RunMetadata:
        """Load metadata for a specific run. Raises FileNotFoundError if missing."""
        meta = self._read_json("runs", run_id, "metadata.json")
        if meta is None:
            raise FileNotFoundError(f"Run {run_id} not found")
        return RunMetadata.from_dict(meta)

    def list_benchmarks(self, run_id: str) -> list[str]:
        """List benchmark names that have results for a run."""
        items = self.storage.list_dir(self._path("runs", run_id))
        return sorted(
            name
            for name in items
            if self.storage.exists(self._path("runs", run_id, name, "result.json"))
        )

    def read_result(self, run_id: str, benchmark: str) -> BenchmarkResult | None:
        """Get aggregated result for a benchmark."""
        BenchmarkResult, _ = _get_eval_types()
        d = self._read_json("runs", run_id, benchmark, "result.json")
        if d is None:
            return None
        try:
            if "pass_at_k" in d:
                raw_pass_at_k = d["pass_at_k"]
                if raw_pass_at_k is None:
                    d["pass_at_k"] = {}
                elif isinstance(raw_pass_at_k, dict):
                    d["pass_at_k"] = {int(k): v for k, v in raw_pass_at_k.items()}
                else:
                    raise TypeError(
                        f"Expected dict or None for pass_at_k, got {type(raw_pass_at_k).__name__}"
                    )
            return BenchmarkResult(**d)
        except (KeyError, TypeError, ValueError) as e:
            logger.warning("Failed to parse result %s/%s: %s", run_id, benchmark, e)
            return None

    def read_trajectories(
        self,
        run_id: str,
        benchmark: str,
        *,
        correct_only: bool = False,
        incorrect_only: bool = False,
        errors_only: bool = False,
    ) -> list[StoredTrajectory]:
        """Get trajectories with optional filtering."""
        _, StoredTrajectory = _get_eval_types()
        from_dict = StoredTrajectory.from_dict
        data = self._read_jsonl_bytes("runs", run_id, benchmark, "trajectories.jsonl")
        if data is None:
            return []
        trajectories: list[StoredTrajectory] = []
        for d in _iter_jsonl_bytes(
            data, self._path("runs", run_id, benchmark, "trajectories.jsonl")
        ):
            try:
                t = from_dict(d)
            except (KeyError, TypeError, ValueError) as e:
                logger.warning("Skipping corrupted trajectory in %s/%s: %s", run_id, benchmark, e)
                continue
            if correct_only and t.reward <= 0:
                continue
            if incorrect_only and (t.reward > 0 or t.error is not None):
                continue
            if errors_only and t.error is None:
                continue
            trajectories.append(t)
        return trajectories

    def read_single_trajectory(
        self, run_id: str, benchmark: str, idx: int
    ) -> StoredTrajectory | None:
        """Get a single trajectory by index, streaming lines and stopping at the first match."""
        _, StoredTrajectory = _get_eval_types()
        from_dict = StoredTrajectory.from_dict
        path = self._path("runs", run_id, benchmark, "trajectories.jsonl")
        data = self._read_jsonl_bytes("runs", run_id, benchmark, "trajectories.jsonl")
        if data is None:
            return None
        for d in _iter_jsonl_bytes(data, path):
            if d.get("idx") != idx:
                continue
            try:
                return from_dict(d)
            except (KeyError, TypeError, ValueError) as e:
                logger.warning("Skipping corrupted trajectory in %s/%s: %s", run_id, benchmark, e)
        return None

    def read_summary(self, run_id: str) -> dict[str, Any] | None:
        """Read the combined summary for a run, or ``None`` if missing."""
        return self._read_json("runs", run_id, "summary.json")

    # ── Writes (for eval runner) ──────────────────────────────────────

    def write_result(self, run_id: str, result: BenchmarkResult) -> None:
        """Save a benchmark result."""
        d = asdict(result)
        if d.get("pass_at_k"):
            d["pass_at_k"] = {str(k): v for k, v in d["pass_at_k"].items()}
        self._write_json(d, "runs", run_id, result.name, "result.json")

    def write_trajectory(self, run_id: str, benchmark: str, traj: StoredTrajectory) -> None:
        """Append one trajectory to the JSONL file."""
        self._append_jsonl(dict(traj.to_dict()), "runs", run_id, benchmark, "trajectories.jsonl")

    def write_summary(self, run_id: str, results: dict[str, BenchmarkResult]) -> None:
        """Save a combined summary."""
        summary = {}
        for name, result in results.items():
            summary[name] = {
                "score": result.score,
                "num_examples": result.num_examples,
                "num_correct": result.num_correct,
                "num_errors": result.num_errors,
            }
        self._write_json(summary, "runs", run_id, "summary.json")

    def delete_run(self, run_id: str) -> None:
        """Delete all data for a run. Idempotent (no error if already gone).

        Removes metadata, summary, and all benchmark result/trajectory files.
        The ``runs.jsonl`` index is append-only and not modified; ``list_runs()``
        checks for ``metadata.json`` existence so deleted runs are excluded.
        """
        for benchmark in self.storage.list_dir(self._path("runs", run_id)):
            result_path = self._path("runs", run_id, benchmark, "result.json")
            trajectories_path = self._path("runs", run_id, benchmark, "trajectories.jsonl")
            if not self.storage.exists(result_path) and not self.storage.exists(trajectories_path):
                continue
            self.storage.remove(result_path)
            self.storage.remove(trajectories_path)
            self.storage.remove_dir(self._path("runs", run_id, benchmark))
        self.storage.remove(self._path("runs", run_id, "metadata.json"))
        self.storage.remove(self._path("runs", run_id, "summary.json"))
        self.storage.remove_dir(self._path("runs", run_id))

    # ── Async variants ────────────────────────────────────────────────

    async def alist_runs(self) -> list[RunMetadata]:
        """Async version of :meth:`list_runs`."""
        return await asyncio.to_thread(self.list_runs)

    async def aread_trajectories(
        self, run_id: str, benchmark: str, **kw: Any
    ) -> list[StoredTrajectory]:
        """Async version of :meth:`read_trajectories`."""
        return await asyncio.to_thread(self.read_trajectories, run_id, benchmark, **kw)

    async def aread_result(self, run_id: str, benchmark: str) -> BenchmarkResult | None:
        """Async version of :meth:`read_result`."""
        return await asyncio.to_thread(self.read_result, run_id, benchmark)
