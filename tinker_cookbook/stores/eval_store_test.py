"""Tests for EvalStore — both constructor forms and delete_run."""

import json
from pathlib import Path

import pytest

from tinker_cookbook.stores.eval_store import EvalStore, RunMetadata
from tinker_cookbook.stores.storage import LocalStorage, storage_join


class TestEvalStorePathConstructor:
    """Tests using the backward-compat ``EvalStore("/path")`` form."""

    def test_create_and_list_runs(self, tmp_path: Path) -> None:
        store = EvalStore(str(tmp_path / "eval"))
        run_id = store.create_run("test-model", ["gsm8k"])
        runs = store.list_runs()
        assert len(runs) == 1
        assert runs[0].run_id == run_id
        assert runs[0].model_name == "test-model"

    def test_run_dir(self, tmp_path: Path) -> None:
        store = EvalStore(str(tmp_path / "eval"))
        run_id = store.create_run("m", ["b"])
        rd = store.run_dir(run_id)
        assert run_id in rd
        assert str(tmp_path) in rd


class TestEvalStoreStorageConstructor:
    """Tests using the new ``EvalStore(storage, prefix)`` form."""

    def test_create_and_list_runs(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "my_eval")
        run_id = store.create_run("test-model", ["gsm8k"])
        # Verify files written under prefix
        assert storage.exists("my_eval/runs.jsonl")
        assert storage.exists(f"my_eval/runs/{run_id}/metadata.json")
        runs = store.list_runs()
        assert len(runs) == 1

    def test_run_dir(self, tmp_path: Path) -> None:
        store = EvalStore(LocalStorage(tmp_path), "eval")
        run_id = store.create_run("m", ["b"])
        rd = store.run_dir(run_id)
        assert "eval/runs" in rd
        assert run_id in rd

    def test_read_run(self, tmp_path: Path) -> None:
        store = EvalStore(LocalStorage(tmp_path), "eval")
        run_id = store.create_run("model-a", ["bench1", "bench2"], checkpoint_name="step_100")
        meta = store.read_run(run_id)
        assert meta.model_name == "model-a"
        assert meta.checkpoint_name == "step_100"
        assert meta.benchmarks == ["bench1", "bench2"]

    def test_read_run_missing(self, tmp_path: Path) -> None:
        store = EvalStore(LocalStorage(tmp_path), "eval")
        with pytest.raises(FileNotFoundError):
            store.read_run("nonexistent")


class TestDeleteRun:
    def test_delete_run_removes_data(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "eval")
        run_id = store.create_run("model", ["gsm8k"])
        # Write some benchmark data
        storage.write(
            f"eval/runs/{run_id}/gsm8k/result.json",
            json.dumps(
                {"name": "gsm8k", "score": 0.5, "num_examples": 10, "num_correct": 5}
            ).encode(),
        )
        storage.write(f"eval/runs/{run_id}/gsm8k/trajectories.jsonl", b"")
        # Verify data exists
        assert len(store.list_runs()) == 1
        assert store.list_benchmarks(run_id) == ["gsm8k"]
        # Delete
        store.delete_run(run_id)
        # Metadata gone → list_runs excludes it
        assert len(store.list_runs()) == 0
        assert not storage.exists(f"eval/runs/{run_id}/metadata.json")
        assert not storage.exists(f"eval/runs/{run_id}/gsm8k/result.json")
        # Directories should be cleaned up too
        assert not (tmp_path / "eval" / "runs" / run_id / "gsm8k").exists()
        assert not (tmp_path / "eval" / "runs" / run_id).exists()

    @pytest.mark.parametrize("prefix", ["", "eval"])
    @pytest.mark.parametrize("with_metadata", [False, True])
    @pytest.mark.parametrize("transcript", [b"", b'{"idx": 0, "reward": 1.0}\n'])
    def test_delete_run_removes_unfinished_benchmark(
        self, tmp_path: Path, prefix: str, with_metadata: bool, transcript: bytes
    ) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, prefix)
        if with_metadata:
            store.create_run("model", ["complete", "unfinished"], run_id="target")
        run_path = storage_join(prefix, "runs", "target")
        storage.write(storage_join(run_path, "complete", "result.json"), b"{}")
        storage.write(storage_join(run_path, "complete", "trajectories.jsonl"), transcript)
        storage.write(storage_join(run_path, "unfinished", "trajectories.jsonl"), transcript)
        storage.write(storage_join(run_path, "summary.json"), b"{}")
        store.create_run("model", [], run_id="target-extra")
        other_store = EvalStore(storage, "other")
        other_store.create_run("model", [], run_id="target")
        index = storage.read(storage_join(prefix, "runs.jsonl"))

        assert store.list_benchmarks("target") == ["complete"]
        store.delete_run("target")
        store.delete_run("target")

        assert not storage.exists(run_path)
        assert store.list_benchmarks("target") == []
        assert [run.run_id for run in store.list_runs()] == ["target-extra"]
        assert storage.read(storage_join(prefix, "runs.jsonl")) == index
        assert store.read_run("target-extra").model_name == "model"
        assert other_store.read_run("target").model_name == "model"

    @pytest.mark.parametrize("prefix", ["", "eval"])
    @pytest.mark.parametrize("with_metadata", [False, True])
    def test_delete_empty_run(self, tmp_path: Path, prefix: str, with_metadata: bool) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, prefix)
        run_path = storage_join(prefix, "runs", "empty")
        if with_metadata:
            store.create_run("model", [], run_id="empty")
        else:
            (tmp_path / run_path).mkdir(parents=True)

        store.delete_run("empty")
        store.delete_run("empty")

        assert not storage.exists(run_path)

    def test_delete_run_leaves_unknown_artifacts(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage)
        store.create_run("model", [], run_id="target")
        storage.write("runs/target/note.txt", b"unrecognized artifact")
        storage.write("runs/target/unfinished/trajectories.jsonl", b"{}\n")

        store.delete_run("target")

        assert not storage.exists("runs/target/unfinished/trajectories.jsonl")
        assert storage.read("runs/target/note.txt") == b"unrecognized artifact"
        assert store.list_runs() == []

    def test_delete_run_idempotent(self, tmp_path: Path) -> None:
        store = EvalStore(LocalStorage(tmp_path), "eval")
        # Deleting a nonexistent run should not raise
        store.delete_run("nonexistent")


class TestRunMetadata:
    def test_from_dict_missing_config(self) -> None:
        """from_dict handles missing config field (backward compat)."""
        d = {
            "run_id": "r1",
            "model_name": "m",
            "checkpoint_path": None,
            "checkpoint_name": None,
            "benchmarks": [],
            "timestamp": "t",
        }
        meta = RunMetadata.from_dict(d)
        assert meta.config == {}

    def test_from_dict_extra_fields(self) -> None:
        """from_dict ignores unknown fields."""
        d = {
            "run_id": "r1",
            "model_name": "m",
            "checkpoint_path": None,
            "checkpoint_name": None,
            "benchmarks": [],
            "timestamp": "t",
            "unknown_field": "ignored",
        }
        meta = RunMetadata.from_dict(d)
        assert meta.run_id == "r1"


class TestEvalStoreValidationAndStreaming:
    def test_non_object_json_and_invalid_utf8_handled_safely(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "eval")

        # Non-object JSON files (array, null, primitive) must return None, not crash callers.
        storage.write("eval/runs/run_list/metadata.json", b"[1, 2, 3]")
        storage.write("eval/runs/run_null/metadata.json", b"null")
        storage.write("eval/runs/run_utf8/metadata.json", b"\xff\xfe{}")
        run_id = store.create_run("model-a", ["bench1"])

        runs = store.list_runs()
        assert [r.run_id for r in runs] == [run_id]
        with pytest.raises(FileNotFoundError):
            store.read_run("run_list")
        with pytest.raises(FileNotFoundError):
            store.read_run("run_null")
        with pytest.raises(FileNotFoundError):
            store.read_run("run_utf8")
        assert store.read_summary(run_id) is None

        storage.write("eval/summary_arr.json", b"[1, 2]")
        assert store._read_json("summary_arr.json") is None
        storage.write("eval/summary_badutf8.json", b"\x80\x81")
        assert store._read_json("summary_badutf8.json") is None

    def test_read_result_handles_null_and_non_dict_pass_at_k(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "eval")
        run_id = store.create_run("m", ["b1", "b2", "b3"])

        storage.write(
            f"eval/runs/{run_id}/b1/result.json",
            json.dumps(
                {
                    "name": "b1",
                    "score": 0.5,
                    "num_examples": 10,
                    "num_correct": 5,
                    "pass_at_k": None,
                }
            ).encode(),
        )
        storage.write(
            f"eval/runs/{run_id}/b2/result.json",
            json.dumps(
                {
                    "name": "b2",
                    "score": 0.5,
                    "num_examples": 10,
                    "num_correct": 5,
                    "pass_at_k": [1, 2],
                }
            ).encode(),
        )
        storage.write(
            f"eval/runs/{run_id}/b3/result.json",
            json.dumps(
                {
                    "name": "b3",
                    "score": 0.75,
                    "num_examples": 8,
                    "num_correct": 6,
                    "pass_at_k": {"1": 0.5, "4": 0.875},
                }
            ).encode(),
        )

        r1 = store.read_result(run_id, "b1")
        assert r1 is not None
        assert r1.pass_at_k == {}

        assert store.read_result(run_id, "b2") is None

        r3 = store.read_result(run_id, "b3")
        assert r3 is not None
        assert r3.pass_at_k == {1: 0.5, 4: 0.875}

    def test_read_jsonl_and_trajectories_skip_non_dict_and_preserve_replacement(
        self, tmp_path: Path
    ) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "eval")
        run_id = store.create_run("m", ["bench"])

        valid_line = json.dumps(
            {
                "idx": 1,
                "benchmark": "bench",
                "turns": [{"role": "assistant", "content": "ok", "token_count": 1}],
                "reward": 1.0,
            }
        ).encode("utf-8")
        # Valid JSON object containing an invalid UTF-8 byte inside a string literal
        raw_bad_utf8_in_str = b'{"idx": 2, "benchmark": "bench", "turns": [], "reward": 0.0, "logs": {"raw": "a\xffb"}}'
        payload = (
            b"\n".join(
                [
                    b"123",
                    b'["not", "a", "dict"]',
                    b"null",
                    b"{broken json",
                    valid_line,
                    b'{"idx": 3, "benchmark": "bench", "turns": [{"bad": 1}]}',  # corrupted turn schema
                    b'{"idx": 3, "benchmark": "bench", "turns": [], "reward": 0.5}',  # valid replacement for idx 3
                    raw_bad_utf8_in_str,
                ]
            )
            + b"\n"
        )
        storage.write(f"eval/runs/{run_id}/bench/trajectories.jsonl", payload)

        raw_records = store._read_jsonl("runs", run_id, "bench", "trajectories.jsonl")
        assert len(raw_records) == 4
        assert all(isinstance(r, dict) for r in raw_records)

        trajs = store.read_trajectories(run_id, "bench")
        assert [t.idx for t in trajs] == [1, 3, 2]
        assert trajs[2].logs["raw"] == "a\ufffdb"

    def test_read_single_trajectory_streams_and_stops_early(self, tmp_path: Path) -> None:
        storage = LocalStorage(tmp_path)
        store = EvalStore(storage, "eval")
        run_id = store.create_run("m", ["bench"])

        lines = [
            json.dumps({"idx": i, "benchmark": "bench", "turns": [], "reward": float(i)})
            for i in range(10)
        ]
        # Insert a corrupted line with idx=5 before the valid idx=5 to confirm fallback continuation
        lines[5:5] = [
            "not-json",
            "42",
            json.dumps({"idx": 5, "benchmark": "bench", "turns": ["bad_turn"]}),
        ]
        storage.write(
            f"eval/runs/{run_id}/bench/trajectories.jsonl", ("\n".join(lines) + "\n").encode()
        )

        t5 = store.read_single_trajectory(run_id, "bench", 5)
        assert t5 is not None
        assert t5.idx == 5
        assert t5.reward == 5.0
        assert store.read_single_trajectory(run_id, "bench", 999) is None
