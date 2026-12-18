"""Cookbook renderer backed by the ``tml_renderers`` Qwen4 renderer."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Literal

from tinker_cookbook.renderers.tml_renderers_adapter import TmlRenderersRenderer
from tinker_cookbook.tokenizer_utils import TmlTokenizer, Tokenizer

if TYPE_CHECKING:
    from tml_renderers import renderer as tml_renderer  # pyright: ignore[reportMissingImports]

Qwen4ReasoningEffort = Literal["xhigh", "high", "low"]


class Qwen4Renderer(TmlRenderersRenderer):
    """Renderer adapter for Qwen4. ``support_thinking=False`` writes the effort ``off``."""

    renderer_name = "qwen4"

    def __init__(
        self,
        tokenizer: Tokenizer,
        reasoning_effort: Qwen4ReasoningEffort = "high",
        support_thinking: bool = True,
        strip_thinking_from_history: bool = False,
    ):
        self.reasoning_effort: Qwen4ReasoningEffort = reasoning_effort
        self.support_thinking = support_thinking
        self.strip_thinking_from_history = strip_thinking_from_history
        super().__init__(tokenizer)

    def _build_tml_renderer(self, tml_tokenizer: TmlTokenizer) -> tml_renderer.Renderer:
        renderers = import_module("tml_renderers.renderers")
        # The wheel renderer builds its own tokenizer, so only check that the two match.
        qwen4_tokenizer = import_module("tml_renderers.tokenizers").Qwen4Tokenizer
        if not isinstance(tml_tokenizer, qwen4_tokenizer):
            raise TypeError(
                f"qwen4 needs the Qwen4 tokenizer, got {type(tml_tokenizer).__name__}. "
                "Use get_tokenizer('Qwen/Qwen4-35B-A3B')."
            )
        return renderers.Qwen4(
            reasoning_effort=self.reasoning_effort,
            support_thinking=self.support_thinking,
            strip_thinking_from_history=self.strip_thinking_from_history,
        )

    def _parse_error_types(self) -> tuple[type[Exception], ...]:
        return (ValueError,)
