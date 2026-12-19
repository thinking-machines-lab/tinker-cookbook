import pytest

from tinker_cookbook.recipes.sl_basic import build_config_blueprint


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [("thinkingmachines/Inkling-2-Mini-Base", "tml_v0"), ("Qwen/Qwen3.5-9B", "qwen3_5")],
)
def test_default_renderer(model_name: str, expected: str):
    assert build_config_blueprint(model_name).make().renderer_name == expected
