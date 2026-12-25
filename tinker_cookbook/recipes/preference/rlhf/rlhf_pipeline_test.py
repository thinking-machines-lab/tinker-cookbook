import pytest
from tml_renderers import renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook.model_info import get_default_renderer
from tinker_cookbook.recipes.preference.rlhf import rlhf_pipeline
from tinker_cookbook.recipes.preference.rlhf.rlhf_pipeline import (
    CLIConfig,
    check_reward_model_renderer,
)


def test_default_base_model_puts_the_label_first():
    check_reward_model_renderer(CLIConfig().base_model)


def test_rejects_a_renderer_that_does_not_put_the_label_first():
    # Qwen35 trains on "\n" before the label.
    with pytest.raises(ValueError, match=r"Qwen/Qwen3\.5-9B.*Qwen35"):
        check_reward_model_renderer("Qwen/Qwen3.5-9B")


def test_check_runs_before_the_sft_stage(monkeypatch: pytest.MonkeyPatch):
    stages_run = []
    monkeypatch.setattr(rlhf_pipeline, "sft_stage", lambda *a, **k: stages_run.append("sft"))
    monkeypatch.setattr(rlhf_pipeline, "train_rm", lambda *a, **k: stages_run.append("rm"))
    with pytest.raises(ValueError):
        rlhf_pipeline.cli_main(CLIConfig(base_model="Qwen/Qwen3.5-9B", run_rl=False))
    assert stages_run == []


def test_default_policy_and_reward_model_renderers(monkeypatch: pytest.MonkeyPatch):
    policy_renderers = []
    monkeypatch.setattr(
        rlhf_pipeline,
        "sft_stage",
        lambda *a, renderer, **k: policy_renderers.append(renderer),
    )
    cli = CLIConfig(run_rm=False, run_rl=False)
    rlhf_pipeline.cli_main(cli)
    assert policy_renderers == [renderers.Inkling2()]


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("thinkingmachines/Inkling-2-Mini-Base:peft:262144", renderers.Inkling2()),
        ("Qwen/Qwen3.5-9B:peft:262144", get_default_renderer("Qwen/Qwen3.5-9B")),
    ],
)
def test_policy_renderer(model_name: str, expected: Renderer):
    assert rlhf_pipeline._policy_renderer(model_name, None) == expected
