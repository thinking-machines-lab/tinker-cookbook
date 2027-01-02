from tml_renderers import renderers

from tinker_cookbook.preference.types import (
    Comparison,
    ComparisonRendererFromChatRenderer,
    LabeledComparison,
)

_MARKERS = ["==== Completion A ====", "==== Completion B ====", "==== Preference ===="]


def test_qwen35_renders_a_comparison_with_the_markers_in_order() -> None:
    comparison = Comparison(
        prompt_conversation=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ],
        completion_A=[{"role": "assistant", "content": "Hello"}],
        completion_B=[{"role": "assistant", "content": "Hey"}],
    )
    comparison_renderer = ComparisonRendererFromChatRenderer(renderers.Qwen35())

    prompt = comparison_renderer.build_generation_prompt(comparison)
    comparison_renderer.to_model_input_weights(LabeledComparison(comparison=comparison, label="A"))

    text = comparison_renderer.tokenizer.decode(prompt.to_ints())
    positions = [text.index(marker) for marker in _MARKERS]
    assert positions == sorted(positions)
