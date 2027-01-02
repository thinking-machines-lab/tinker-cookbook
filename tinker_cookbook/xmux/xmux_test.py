"""Unit tests for xmux control refresh, core metadata merging, and path utilities."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tinker_cookbook.xmux.control import (
    ControlWindow,
    JobInfo,
    JobStatus,
    PaneJobInfo,
    SessionMetadata,
    WindowJobInfo,
)
from tinker_cookbook.xmux.core import SwarmConfig, _merge_metadata, launch_swarm
from tinker_cookbook.xmux.utils import (
    SymbolPath,
    abbreviate_path,
    find_common_prefix,
    generate_unique_names,
    get_symbol_path,
)


def test_find_common_prefix_boundaries() -> None:
    assert find_common_prefix([]) == ""
    assert find_common_prefix(["a/b/c"]) == "a/b/"
    assert find_common_prefix(["exp/run_1", "exp/run_2"]) == "exp/run_"
    assert find_common_prefix(["exp/run1", "exp/run2"]) == "exp/"
    assert find_common_prefix(["alpha1", "alpha2"]) == ""


@pytest.mark.parametrize("max_len", [0, 1, 2, 3, 4, 10, 20])
def test_abbreviate_path_respects_max_length(max_len: int) -> None:
    result = abbreviate_path("very_long_experiment_name/learning_rate_sweep", max_length=max_len)
    assert len(result) <= max_len
    if max_len == 0:
        assert result == ""


def test_generate_unique_names_large_collision_set_and_literal_conflict() -> None:
    paths = [f"exp/identical_prefix/run_{i:05d}" for i in range(2000)]
    names = generate_unique_names(paths, max_length=12)
    assert len(names) == len(set(names)) == 2000
    assert all(len(n) <= 12 for n in names)

    # Literal collision with auto-suffixed name must still yield distinct names.
    conflict_paths = ["exp/a", "exp/a", "exp/a-2"]
    conflict_names = generate_unique_names(conflict_paths, max_length=20)
    assert len(set(conflict_names)) == 3


def test_symbol_path_from_string_handles_extra_colons() -> None:
    sym = SymbolPath.from_string("pkg.sub:Class:extra")
    assert sym.module == "pkg.sub:Class"
    assert sym.name == "extra"


def test_get_symbol_path_does_not_match_sibling_prefix_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "exp"
    sibling = tmp_path / "exp_extra"
    pkg.mkdir()
    sibling.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "child.py").write_text("def run(): pass\n")
    (sibling / "other.py").write_text("def run(): pass\n")

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        child_mod = importlib.import_module("exp.child")
    finally:
        monkeypatch.undo()
    assert get_symbol_path(child_mod.run) == SymbolPath("exp.child", "run")

    # With only `pkg` (not its parent `tmp_path`) on sys.path, a file in the
    # sibling directory `exp_extra` must not match `exp` via string startswith.
    monkeypatch.setattr(sys, "path", [str(pkg), *[p for p in sys.path if p != str(tmp_path)]])
    fake_fn = MagicMock()
    fake_fn.__module__ = "__main__"
    fake_fn.__name__ = "run"
    monkeypatch.setattr("inspect.getfile", lambda _fn: str(sibling / "other.py"))
    with pytest.raises(ValueError, match="Could not find valid importable module name"):
        get_symbol_path(fake_fn)


def test_merge_metadata_preserves_existing_pane_titles() -> None:
    existing = SessionMetadata(
        session_name="s1",
        sweep_name="sweep",
        total_jobs=2,
        window_groups={"workers": 2},
        pane_titles={"workers": ["a", "b"]},
        job_mapping={"1": WindowJobInfo(window_name="workers", panes={})},
    )
    added = SessionMetadata(
        session_name="s1",
        sweep_name="sweep",
        total_jobs=1,
        window_groups={"workers": 1},
        pane_titles={"workers": ["c"]},
        job_mapping={"2": WindowJobInfo(window_name="workers-2", panes={})},
    )
    merged = _merge_metadata(existing, added)
    assert merged.total_jobs == 3
    assert merged.pane_titles == {"workers": ["a", "b", "c"]}
    assert merged.job_mapping is not None
    assert set(merged.job_mapping) == {"1", "2"}


def test_launch_swarm_rejects_non_positive_max_panes() -> None:
    cfg = SwarmConfig(sweep_name="test", max_panes_per_window=0)
    with pytest.raises(ValueError, match="max_panes_per_window"):
        launch_swarm([], cfg)


def test_control_window_init_without_metadata_and_small_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cw = ControlWindow("nonexistent-session")
    assert cw.metadata.session_name == "nonexistent-session"
    assert cw.jobs == []

    # Small terminal height (list_height <= 0) draws only the 2 header lines and no job rows.
    fake_scr = MagicMock()
    cw.jobs = [
        JobInfo(window_index=1, window_name="w1", log_relpath="r1", status=JobStatus.RUNNING)
    ]
    cw.selected_index = 0
    cw.draw_jobs(fake_scr, height=10, width=80)
    assert fake_scr.addstr.call_count == 2
    assert [c.args[0] for c in fake_scr.addstr.call_args_list] == [5, 6]


def test_control_window_refresh_uses_single_tmux_call_and_pane_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    xmux_dir = tmp_path / "experiments" / ".xmux"
    xmux_dir.mkdir(parents=True)

    # Prepare marker files for completed, failed, and unknown dead panes.
    for rel, marker in [
        ("run/win0", ".completed"),
        ("run/win1_p2", ".failed"),
    ]:
        d = tmp_path / "experiments" / rel
        d.mkdir(parents=True)
        (d / marker).write_text("")

    meta = SessionMetadata(
        session_name="s1",
        job_mapping={
            "1": WindowJobInfo(
                window_name="single",
                panes={"0": PaneJobInfo(log_relpath="run/win0", display_name="single")},
            ),
            "2": WindowJobInfo(
                window_name="grouped",
                panes={
                    "0": PaneJobInfo(log_relpath="run/win1_p0", display_name="p0"),
                    "2": PaneJobInfo(log_relpath="run/win1_p2", display_name="p2"),
                    "3": PaneJobInfo(log_relpath="run/win1_p3", display_name="p3"),
                },
            ),
        },
    )
    (xmux_dir / "s1.json").write_text(meta.model_dump_json())

    tmux_output = "\n".join(
        [
            "0\tcontrol\t0\t100\t1",
            "1\tsingle\t0\t101\t1",
            "2\tgrouped\t0\t102\t0",
            "2\tgrouped\t2\t103\t1",
            "2\tgrouped\t3\t104\t1",
        ]
    )
    fake_proc = subprocess.CompletedProcess(args=[], returncode=0, stdout=tmux_output, stderr="")
    cw = ControlWindow("s1")
    with patch("tinker_cookbook.xmux.control.subprocess.run", return_value=fake_proc) as mock_run:
        cw.refresh_jobs()

    assert mock_run.call_count == 1
    assert mock_run.call_args is not None
    cmd = mock_run.call_args.args[0]
    assert cmd[:3] == ["tmux", "list-panes", "-s"]

    by_rel = {j.log_relpath: j for j in cw.jobs}
    assert set(by_rel) == {"run/win0", "run/win1_p0", "run/win1_p2", "run/win1_p3"}
    assert by_rel["run/win0"].status == JobStatus.COMPLETED
    assert by_rel["run/win1_p0"].status == JobStatus.RUNNING
    assert by_rel["run/win1_p2"].status == JobStatus.FAILED
    assert by_rel["run/win1_p3"].status == JobStatus.UNKNOWN
    assert by_rel["run/win1_p3"].pane_index == 3


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")
def test_control_window_live_tmux_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    session_name = f"xmux_test_{uuid.uuid4().hex[:8]}"
    xmux_dir = tmp_path / "experiments" / ".xmux"
    xmux_dir.mkdir(parents=True)
    (tmp_path / "experiments" / "r" / "a").mkdir(parents=True)
    (tmp_path / "experiments" / "r" / "a" / ".completed").write_text("")

    meta = SessionMetadata(
        session_name=session_name,
        job_mapping={
            "1": WindowJobInfo(
                window_name="workers",
                panes={
                    "0": PaneJobInfo(log_relpath="r/a", display_name="a"),
                    "1": PaneJobInfo(log_relpath="r/b", display_name="b"),
                },
            )
        },
    )
    (xmux_dir / f"{session_name}.json").write_text(meta.model_dump_json())

    try:
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session_name, "-n", "control", "sleep 30"],
            check=True,
        )
        subprocess.run(
            ["tmux", "new-window", "-t", f"{session_name}:1", "-n", "workers", "sleep 30"],
            check=True,
        )
        subprocess.run(
            ["tmux", "split-window", "-t", f"{session_name}:1", "sleep 30"],
            check=True,
        )
        cw = ControlWindow(session_name)
        cw.refresh_jobs()
        assert len(cw.jobs) == 2
        assert {j.pane_index for j in cw.jobs} == {0, 1}
        assert all(j.status == JobStatus.RUNNING for j in cw.jobs)
        assert all(j.pid is not None and j.pid > 0 for j in cw.jobs)
    finally:
        subprocess.run(["tmux", "kill-session", "-t", session_name], check=False)
        assert os.path.exists(xmux_dir / f"{session_name}.json")
        assert sys.version_info >= (3, 10)
