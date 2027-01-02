"""Names of the old renderer API from the last release stay importable, with a DeprecationWarning."""

import importlib
import subprocess
import sys

import pytest

DEPRECATED_NAMES = [
    ("tinker_cookbook.checkpoint_utils", "RENDERER_NAME_METADATA_KEY"),
    ("tinker_cookbook.checkpoint_utils", "add_renderer_name_to_user_metadata"),
    ("tinker_cookbook.checkpoint_utils", "check_renderer_name_for_checkpoint"),
    ("tinker_cookbook.checkpoint_utils", "check_renderer_name_for_checkpoint_async"),
    ("tinker_cookbook.checkpoint_utils", "get_renderer_name_from_checkpoint"),
    ("tinker_cookbook.checkpoint_utils", "get_renderer_name_from_checkpoint_async"),
    ("tinker_cookbook.checkpoint_utils", "resolve_renderer_name_from_checkpoint_or_default"),
    ("tinker_cookbook.checkpoint_utils", "resolve_renderer_name_from_checkpoint_or_default_async"),
    ("tinker_cookbook.model_info", "get_recommended_renderer_name"),
    ("tinker_cookbook.model_info", "get_recommended_renderer_names"),
    ("tinker_cookbook.model_info", "warn_if_renderer_not_recommended"),
    ("tinker_cookbook.tokenizer_utils", "SupportsTmlTokenizer"),
    ("tinker_cookbook.tokenizer_utils", "TmlTokenizerFamily"),
    ("tinker_cookbook.tokenizer_utils", "ensure_tml_renderers_importable"),
    ("tinker_cookbook.tokenizer_utils", "is_tml_renderers_model"),
]


@pytest.mark.parametrize(("module", "name"), DEPRECATED_NAMES)
def test_deprecated_name_imports_and_warns(module: str, name: str):
    with pytest.warns(DeprecationWarning) as record:
        value = getattr(importlib.import_module(module), name)

    assert value is not None
    [warning] = [w for w in record if f"'{module}.{name}' is deprecated" in str(w.message)]
    assert "removed in version 0.10.0" in str(warning.message)
    assert "_legacy" not in str(warning.message)
    assert warning.filename == __file__


def test_modules_with_deprecated_names_do_not_load_the_old_package():
    modules = sorted({module for module, _ in DEPRECATED_NAMES})
    code = (
        "import sys; "
        + "; ".join(f"import {m}" for m in modules)
        + "; print('tinker_cookbook.renderers' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert out.stdout.strip() == "False"
