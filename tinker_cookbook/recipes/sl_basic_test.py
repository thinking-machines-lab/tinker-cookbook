from tml_renderers import renderers

from tinker_cookbook.recipes.sl_basic import build_config_blueprint


def test_mini_base_gets_the_inkling_chat_format():
    blueprint = build_config_blueprint("thinkingmachines/Inkling-2-Mini-Base")
    assert blueprint.make().dataset_builder.get_renderer() == renderers.Inkling2()
