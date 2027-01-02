import subprocess
import sys
import types
from pathlib import Path

import pytest

from tinker_cookbook.utils.code_state import code_state


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path, *, commit: bool = True) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    if commit:
        (repo / "file.txt").write_text("initial\n", encoding="utf-8")
        _git(repo, "add", "file.txt")
        _git(repo, "commit", "-q", "-m", "initial")


def _module_for(name: str, path: Path, *, is_pkg: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    if is_pkg:
        mod.__path__ = [str(path)]
        mod.__file__ = str(path / "__init__.py")
    else:
        mod.__file__ = str(path)
    return mod


def test_code_state_empty_path_namespace_package_raises_value_error(tmp_path: Path):
    ns_empty = types.ModuleType("empty_ns_pkg")
    ns_empty.__path__ = []
    with pytest.raises(ValueError, match="empty __path__"):
        code_state([ns_empty])

    # Empty __path__ falls back to __file__ when available
    repo = tmp_path / "repo"
    _init_repo(repo)
    mod = types.ModuleType("empty_path_with_file")
    mod.__path__ = []
    mod.__file__ = str(repo / "file.txt")
    out = code_state([mod])
    assert f"### repo: {repo.resolve()} @" in out


def test_code_state_builtin_module_and_bad_arg_raise_without_assert(tmp_path: Path):
    with pytest.raises(TypeError, match="module object or import path string"):
        code_state([123])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="lacks __file__/__path__"):
        code_state([sys])

    # Verify runtime validation still holds under python -O (asserts stripped)
    proc = subprocess.run(
        [
            sys.executable,
            "-O",
            "-c",
            (
                "import sys; "
                "from tinker_cookbook.utils.code_state import code_state\n"
                "for arg, exc in (([123], TypeError), ([sys], ValueError)):\n"
                "    try:\n"
                "        code_state(arg)\n"
                "    except exc:\n"
                "        pass\n"
                "    else:\n"
                "        raise SystemExit(f'Expected {exc} for {arg}')\n"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_code_state_missing_git_binary_falls_back_gracefully(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    mod = _module_for("outside_git", tmp_path / "m.py")
    monkeypatch.setenv("PATH", "")
    out = code_state([mod])
    assert "### module: outside_git (not in a git repository)" in out
    assert f"module_path: {tmp_path.resolve()}" in out


def test_code_state_unborn_head_reports_staged_and_unstaged_changes(tmp_path: Path):
    # Empty unborn repo (no commits, no tracked/staged changes)
    empty_repo = tmp_path / "empty_unborn"
    _init_repo(empty_repo, commit=False)
    mod_empty = _module_for("mod_empty", empty_repo / "x.py")
    out_empty = code_state([mod_empty])
    assert "@ UNKNOWN\n" in out_empty
    assert "(no HEAD commit; no tracked changes)" in out_empty

    # Unborn repo with staged file and further unstaged edit
    dirty_repo = tmp_path / "dirty_unborn"
    _init_repo(dirty_repo, commit=False)
    f = dirty_repo / "new.py"
    f.write_text("x = 1\n", encoding="utf-8")
    _git(dirty_repo, "add", "new.py")
    f.write_text("x = 2\n", encoding="utf-8")
    mod_dirty = _module_for("mod_dirty", dirty_repo / "new.py")
    out_dirty = code_state([mod_dirty])
    assert "@ UNKNOWN\n" in out_dirty
    assert "-- repo-wide (no HEAD commit; staged+unstaged) --" in out_dirty
    assert "+x = 1" in out_dirty
    assert "-x = 1" in out_dirty
    assert "+x = 2" in out_dirty


def test_code_state_non_utf8_diff_bytes_produce_valid_utf8(tmp_path: Path):
    repo = tmp_path / "nonutf8"
    _init_repo(repo)
    (repo / "file.txt").write_bytes(b"initial\n\xff\xfe\x80bad\n")
    mod = _module_for("mod_nonutf8", repo / "file.txt")

    out = code_state([mod])
    assert "-- repo-wide (vs HEAD, staged+unstaged) --" in out
    assert "bad" in out
    assert "\ufffd" in out
    # Must always encode cleanly to UTF-8 (as required by TrainingRunStore.write_code_diff)
    out.encode("utf-8")


def test_code_state_clean_and_dirty_git_repo_and_dedup(tmp_path: Path):
    repo = tmp_path / "normal"
    _init_repo(repo)
    pkg_dir = repo / "pkg_a"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    mod_b_path = repo / "mod_b.py"
    mod_b_path.write_text("y = 1\n", encoding="utf-8")
    _git(repo, "add", "pkg_a/__init__.py", "mod_b.py")
    _git(repo, "commit", "-q", "-m", "add modules")

    pkg_a = _module_for("pkg_a", pkg_dir, is_pkg=True)
    mod_b = _module_for("mod_b", mod_b_path)

    out_clean = code_state([pkg_a, mod_b, mod_b])
    head = _git(repo, "rev-parse", "HEAD")
    assert f"### repo: {repo.resolve()} @ {head}\n" in out_clean
    assert "modules: mod_b, pkg_a\n" in out_clean
    assert "(no local changes)" in out_clean

    (repo / "file.txt").write_text("changed\n", encoding="utf-8")
    out_dirty = code_state([pkg_a])
    assert "-- repo-wide (vs HEAD, staged+unstaged) --" in out_dirty
    assert "-initial" in out_dirty
    assert "+changed" in out_dirty


def test_code_state_pep420_namespace_package(tmp_path: Path):
    repo = tmp_path / "ns_repo"
    _init_repo(repo)
    ns_dir = repo / "my_ns"
    ns_dir.mkdir()
    (ns_dir / "sub.py").write_text("z = 1\n", encoding="utf-8")
    sys.path.insert(0, str(repo))
    try:
        out = code_state(["my_ns"])
    finally:
        sys.path.remove(str(repo))
        sys.modules.pop("my_ns", None)
    head = _git(repo, "rev-parse", "HEAD")
    assert f"### repo: {repo.resolve()} @ {head}\n" in out
    assert "modules: my_ns\n" in out


def test_code_state_ignores_external_diff_driver(tmp_path: Path):
    repo = tmp_path / "ext_diff"
    _init_repo(repo)
    _git(repo, "config", "diff.external", "false")
    (repo / "file.txt").write_text("modified\n", encoding="utf-8")
    mod = _module_for("mod_ext", repo / "file.txt")
    out = code_state([mod])
    assert "-- repo-wide (vs HEAD, staged+unstaged) --" in out
    assert "-initial" in out
    assert "+modified" in out
