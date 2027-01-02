from __future__ import annotations

import importlib
import subprocess
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import ModuleType
from typing import cast


def _ensure_module(obj: str | ModuleType) -> ModuleType:
    if isinstance(obj, ModuleType):
        return obj
    if not isinstance(obj, str):
        raise TypeError("Each item in modules must be a module object or import path string")
    return importlib.import_module(obj)


def _find_module_dir(mod: ModuleType) -> Path:
    mod_file = cast(str | None, getattr(mod, "__file__", None))
    mod_path_list = cast(Iterable[str] | None, getattr(mod, "__path__", None))
    if mod_path_list is not None:
        first_path = next(iter(mod_path_list), None)
        if first_path:
            return Path(first_path).resolve()
    if mod_file is not None:
        return Path(mod_file).resolve().parent
    if mod_path_list is not None:
        raise ValueError(f"Module {mod!r} has an empty __path__ and no __file__")
    raise ValueError(f"Module {mod!r} lacks __file__/__path__")


def _run_git(args: list[str]) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(["git", *args], check=False, capture_output=True)
    except OSError:
        return None


def _git_toplevel(start_dir: Path) -> Path | None:
    completed = _run_git(["-C", str(start_dir), "rev-parse", "--show-toplevel"])
    if completed is None or completed.returncode != 0:
        return None
    stdout = completed.stdout.decode("utf-8", errors="replace").strip()
    return Path(stdout).resolve() if stdout else None


def _git_rev(repo_root: Path) -> str:
    completed = _run_git(["-C", str(repo_root), "rev-parse", "HEAD"])
    if completed is None or completed.returncode != 0:
        return "UNKNOWN"
    return completed.stdout.decode("utf-8", errors="replace").strip() or "UNKNOWN"


def _git_diff_vs_head(repo_root: Path, *, has_head: bool) -> str:
    """Return a repo-wide unified diff of working tree + index (staged and
    unstaged) relative to HEAD, or staged+unstaged fallback when no HEAD exists."""
    if has_head:
        completed = _run_git(["-C", str(repo_root), "diff", "--no-color", "--no-ext-diff", "HEAD"])
        if completed is not None and completed.returncode == 0:
            return completed.stdout.decode("utf-8", errors="replace")

    staged_proc = _run_git(
        ["-C", str(repo_root), "diff", "--no-color", "--no-ext-diff", "--cached"]
    )
    unstaged_proc = _run_git(["-C", str(repo_root), "diff", "--no-color", "--no-ext-diff"])
    parts: list[str] = []
    if staged_proc is not None and staged_proc.returncode == 0:
        staged = staged_proc.stdout.decode("utf-8", errors="replace").rstrip()
        if staged:
            parts.append(staged)
    if unstaged_proc is not None and unstaged_proc.returncode == 0:
        unstaged = unstaged_proc.stdout.decode("utf-8", errors="replace").rstrip()
        if unstaged:
            parts.append(unstaged)
    return "\n".join(parts) + "\n" if parts else ""


def code_state(modules: Sequence[str | ModuleType] = ("tinker_cookbook",)) -> str:
    """Capture the current code state for one or more Python modules as a diff string.

    For each module this function locates its filesystem path, discovers the
    enclosing Git repository, records the current commit hash (HEAD), and
    includes combined staged+unstaged changes (``git diff HEAD``) for the
    entire repository.  The output is suitable for storage alongside experiment
    metadata to reproduce the exact code state later.

    Args:
        modules (Sequence[str | ModuleType]): Module import names
            (e.g. ``"tinker_cookbook.rl"``) or already-imported module objects.

    Returns:
        str: Concatenated sections, one per repository, each beginning with
            a header of the form
            ``### repo: <repo_root> @ <commit_hash>`` followed by the
            repo-wide diff.  Modules not in a Git repository get a short
            note instead.

    Example::

        state = code_state(["tinker_cookbook", "tinker"])
        with open("code.diff", "w") as f:
            f.write(state)
    """
    sections: list[str] = []

    # Group modules by their enclosing repo and track non-git modules
    repos_to_modules: dict[Path, list[str]] = {}
    nongit_modules: list[tuple[str, Path]] = []

    for obj in modules:
        mod = _ensure_module(obj)
        mod_name = mod.__name__
        mod_dir = _find_module_dir(mod)
        repo_root = _git_toplevel(mod_dir)

        if repo_root is None:
            nongit_modules.append((mod_name, mod_dir))
            continue

        if repo_root not in repos_to_modules:
            repos_to_modules[repo_root] = []
        if mod_name not in repos_to_modules[repo_root]:
            repos_to_modules[repo_root].append(mod_name)

    # Emit one section per repo with a single repo-wide diff
    for repo_root in sorted(repos_to_modules.keys(), key=lambda p: str(p)):
        head = _git_rev(repo_root)
        has_head = head != "UNKNOWN"
        diff_repo = _git_diff_vs_head(repo_root, has_head=has_head)
        mod_names = ", ".join(sorted(repos_to_modules[repo_root]))
        header = f"### repo: {repo_root} @ {head}\nmodules: {mod_names}\n"
        if has_head:
            if diff_repo:
                body = "-- repo-wide (vs HEAD, staged+unstaged) --\n" + diff_repo.rstrip() + "\n"
            else:
                body = "(no local changes)\n"
        else:
            if diff_repo:
                body = (
                    "-- repo-wide (no HEAD commit; staged+unstaged) --\n"
                    + diff_repo.rstrip()
                    + "\n"
                )
            else:
                body = "(no HEAD commit; no tracked changes)\n"
        sections.append(header + body)

    # Notes for modules not in a git repo
    for mod_name, mod_dir in nongit_modules:
        sections.append(
            f"### module: {mod_name} (not in a git repository)\nmodule_path: {mod_dir}\n"
        )

    return "\n".join(sections)
