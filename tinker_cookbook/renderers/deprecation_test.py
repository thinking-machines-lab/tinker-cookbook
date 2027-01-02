"""The deprecated renderer package and the rest of the cookbook stay apart."""

import ast
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = _ROOT / "renderers"
# Deprecated helpers outside the package that import it lazily, when called.
_DEPRECATED_HELPERS = {("supervised/data.py", "conversation_to_datum")}
# The cookbook modules that the package imported in the last release, the new home of its message
# types, and the deprecation helpers.
_PACKAGE_DEPENDENCIES = {
    "tinker_cookbook.exceptions",
    "tinker_cookbook.image_processing_utils",
    "tinker_cookbook.messages",
    "tinker_cookbook.third_party.openai_compat",
    "tinker_cookbook.third_party.tml_renderers_compat",
    "tinker_cookbook.tokenizer_utils",
    "tinker_cookbook.utils.deprecation",
}


def _imported_module(node: ast.ImportFrom, rel: str) -> str:
    """The absolute name of the module that ``node`` imports from, for a file at ``rel``."""
    if node.level == 0:
        return node.module or ""
    package = ["tinker_cookbook", *Path(rel).parent.parts]
    base = package[: len(package) - node.level + 1]
    return ".".join([*base, node.module] if node.module else base)


def _is_old_package_import(node: ast.AST, rel: str) -> bool:
    if isinstance(node, ast.ImportFrom):
        module = _imported_module(node, rel)
        if module == "tinker_cookbook.renderers" or module.startswith("tinker_cookbook.renderers."):
            return True
        return module == "tinker_cookbook" and any(a.name == "renderers" for a in node.names)
    return isinstance(node, ast.Import) and any(
        a.name == "tinker_cookbook.renderers" or a.name.startswith("tinker_cookbook.renderers.")
        for a in node.names
    )


def _imports_old_package(tree: ast.Module, rel: str) -> bool:
    for node in tree.body:
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING":
            continue
        allowed = isinstance(node, ast.FunctionDef) and (rel, node.name) in _DEPRECATED_HELPERS
        if not allowed and any(_is_old_package_import(n, rel) for n in ast.walk(node)):
            return True
    return False


def test_no_module_outside_the_package_imports_it():
    offenders = [
        str(path.relative_to(_ROOT))
        for path in _ROOT.rglob("*.py")
        if _PACKAGE not in path.parents
        and _imports_old_package(ast.parse(path.read_text()), str(path.relative_to(_ROOT)))
    ]
    assert offenders == []


def _cookbook_modules_imported(tree: ast.Module, rel: str) -> set[str]:
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = _imported_module(node, rel)
            if module == "tinker_cookbook":
                modules |= {f"tinker_cookbook.{a.name}" for a in node.names}
            elif module.startswith("tinker_cookbook."):
                modules.add(module)
        elif isinstance(node, ast.Import):
            modules |= {a.name for a in node.names if a.name.startswith("tinker_cookbook.")}
    return {m for m in modules if not m.startswith("tinker_cookbook.renderers")}


def test_package_imports_only_its_original_dependencies():
    extra = {
        str(path.relative_to(_ROOT)): sorted(
            _cookbook_modules_imported(ast.parse(path.read_text()), str(path.relative_to(_ROOT)))
            - _PACKAGE_DEPENDENCIES
        )
        for path in _PACKAGE.rglob("*.py")
        if not path.name.endswith("_test.py")
    }
    assert {rel: mods for rel, mods in extra.items() if mods} == {}


def test_importing_the_package_warns_at_the_import():
    # A subprocess, because the package warns only on its first import in a process.
    out = subprocess.run(
        [
            sys.executable,
            "-W",
            "always::DeprecationWarning",
            "-c",
            "import tinker_cookbook.renderers",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert (
        "<string>:1: DeprecationWarning: 'tinker_cookbook.renderers' is deprecated." in out.stderr
    )
    assert "removed in version 0.10.0" in out.stderr
