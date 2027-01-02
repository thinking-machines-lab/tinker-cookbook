import pytest
from tml_renderers import renderers

from tinker_cookbook.recipes.chat_sl import train as chat_sl
from tinker_cookbook.recipes.distillation import off_policy_reasoning

MINI_BASE = "thinkingmachines/Inkling-2-Mini-Base"


@pytest.mark.parametrize(
    "select",
    [
        pytest.param(chat_sl._renderer, id="chat_sl"),
        pytest.param(off_policy_reasoning._renderer, id="off_policy_reasoning"),
    ],
)
def test_mini_base_gets_the_inkling_chat_format(select):
    renderer = select(f"{MINI_BASE}:peft:262144", None, "tinker://run/state", base_url=None)
    assert renderer == renderers.Inkling2()
