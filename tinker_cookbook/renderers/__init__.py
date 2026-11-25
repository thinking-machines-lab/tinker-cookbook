"""
Renderers for converting message lists into training and sampling prompts.

Use viz_sft_dataset to visualize the output of different renderers. E.g.,
    python -m tinker_cookbook.supervised.viz_sft_dataset dataset_path=Tulu3Builder renderer_name=role_colon
"""

from collections.abc import Callable
from typing import Any

from tinker_cookbook.exceptions import RendererError
from tinker_cookbook.image_processing_utils import ImageProcessor

# Types and utilities used by external code
from tinker_cookbook.renderers.base import (
    # Content part types
    AudioPart,
    ContentPart,
    ImagePart,
    Message,
    # Streaming types
    MessageDelta,
    ParseFailureKind,
    ParseTermination,
    # Renderer base
    RenderContext,
    Renderer,
    Role,
    StreamingMessageHeader,
    StreamingTextDelta,
    StreamingThinkingDelta,
    TextPart,
    ThinkingPart,
    ToolCall,
    ToolSpec,
    TrainOnWhat,
    UnparsedToolCall,
    Utf8TokenDecoder,
    # Utility functions
    classify_parse_failure,
    ensure_text,
    format_content_as_string,
    get_text_content,
    parse_content_blocks,
)
from tinker_cookbook.tokenizer_utils import Tokenizer

# Global registry for custom renderer factories
_CUSTOM_RENDERER_REGISTRY: dict[str, Callable[[Tokenizer, Any], Renderer]] = {}


def register_renderer(
    name: str,
    factory: Callable[[Tokenizer, Any], Renderer],
) -> None:
    """Register a custom renderer factory in the global registry.

    Once registered, the renderer can be created by passing its name to
    ``get_renderer()``. This is useful for adding support for custom model
    formats without modifying the built-in renderer registry.

    Args:
        name (str): The renderer name. Use a namespaced format
            (e.g., ``"Org/model_renderer"``) to avoid collisions with
            built-in renderers.
        factory (Callable[[Tokenizer, Any], Renderer]): A callable that
            takes ``(tokenizer, image_processor)`` and returns a Renderer
            instance. ``image_processor`` may be None for text-only models.

    Example::

        def my_renderer_factory(tokenizer, image_processor=None):
            return MyCustomRenderer(tokenizer)

        register_renderer("Foo/foo_renderer", my_renderer_factory)
        renderer = get_renderer("Foo/foo_renderer", tokenizer)
    """
    _CUSTOM_RENDERER_REGISTRY[name] = factory


def get_registered_renderer_names() -> list[str]:
    """Return a list of all registered custom renderer names.

    Returns:
        list[str]: Names of all renderers registered via ``register_renderer()``.
            Does not include built-in renderer names.
    """
    return list(_CUSTOM_RENDERER_REGISTRY.keys())


def is_renderer_registered(name: str) -> bool:
    """Check if a renderer name is registered in the custom registry.

    Args:
        name (str): The renderer name to check.

    Returns:
        bool: True if the name has been registered via ``register_renderer()``.
    """
    return name in _CUSTOM_RENDERER_REGISTRY


def unregister_renderer(name: str) -> bool:
    """Unregister a custom renderer factory.

    Args:
        name (str): The renderer name to unregister.

    Returns:
        bool: True if the renderer was found and unregistered, False if it
            was not in the registry.
    """
    if name in _CUSTOM_RENDERER_REGISTRY:
        del _CUSTOM_RENDERER_REGISTRY[name]
        return True
    return False


def get_renderer(
    name: str,
    tokenizer: Tokenizer,
    image_processor: ImageProcessor | None = None,
    model_name: str | None = None,
) -> Renderer:
    """Factory function to create renderers by name.

    Args:
        name (str): Renderer name. Supported values:
            - ``"role_colon"``: Simple role:content format
            - ``"inkling2_role_colon"``: role colon format of Inkling-2-Mini-Base, rendered by tml-renderers
            - ``"llama3"``: Llama 3 chat format
            - ``"qwen3"``: Qwen3 with thinking enabled
            - ``"qwen3_vl"``: Qwen3 vision-language with thinking
            - ``"qwen3_vl_instruct"``: Qwen3 vision-language instruct (no thinking)
            - ``"qwen3_disable_thinking"``: Qwen3 with thinking disabled
            - ``"qwen3_instruct"``: Qwen3 instruct 2507 (no thinking)
            - ``"qwen3_5"``: Qwen3.5 VL with thinking
            - ``"qwen3_5_disable_thinking"``: Qwen3.5 VL with thinking disabled
            - ``"qwen3_5_preserve_thinking"``: Qwen3.5 VL with thinking, keeping earlier
              reasoning in history so multi-turn episodes have the sequence extension property
            - ``"qwen3_8_xhigh_reasoning"``: Qwen3.8 with thinking (reasoning effort xhigh, the HF default)
            - ``"qwen3_8_medium_reasoning"``: Qwen3.8 with thinking, reasoning effort medium
            - ``"qwen3_8_low_reasoning"``: Qwen3.8 with thinking, reasoning effort low
            - ``"qwen3_8_disable_thinking"``: Qwen3.8 with thinking disabled
            - ``"qwen4_high_reasoning"``: Qwen4 with thinking (reasoning effort high, the default)
            - ``"qwen4_xhigh_reasoning"``: Qwen4 with thinking, reasoning effort xhigh
            - ``"qwen4_low_reasoning"``: Qwen4 with thinking, reasoning effort low
            - ``"qwen4_disable_thinking"``: Qwen4 with thinking disabled
            - ``"qwen4_strip_thinking_history"``: Qwen4 with thinking; reasoning before the last user message is dropped (encoder ``preserve_thinking=False``)
            - ``"deepseekv3"``: DeepSeek V3 (defaults to non-thinking mode)
            - ``"deepseekv3_disable_thinking"``: DeepSeek V3 non-thinking (alias)
            - ``"deepseekv3_thinking"``: DeepSeek V3 thinking mode
            - ``"deepseekv4_1"``: DeepSeek V4.1 thinking mode, high reasoning effort (HF default)
            - ``"deepseekv4_1_low_reasoning"``: DeepSeek V4.1 thinking mode, low reasoning effort
            - ``"deepseekv4_1_max_reasoning"``: DeepSeek V4.1 thinking mode, max reasoning effort
            - ``"deepseekv4_1_disable_thinking"``: DeepSeek V4.1 chat mode (no reasoning)
            - ``"deepseekv4_1_preserve_thinking"``: DeepSeek V4.1 thinking mode, keeping earlier
              reasoning in history so multi-turn episodes have the sequence extension property
            - ``"glm5_3_max_reasoning"``: GLM-5.3 / GLM-5.3-Flash with max reasoning effort (HF default)
            - ``"glm5_3_low_reasoning"``: GLM-5.3 / GLM-5.3-Flash with low reasoning effort (thinking cannot be disabled)
            - ``"glm5_3_high_reasoning"``: GLM-5.3 / GLM-5.3-Flash with high reasoning effort
            - ``"kimi_k2"``: Kimi K2 Thinking format
            - ``"kimi_k25"``: Kimi K2.5 with thinking enabled
            - ``"kimi_k25_disable_thinking"``: Kimi K2.5 with thinking disabled
            - ``"kimi_k26"``: Kimi K2.6 with thinking enabled (HF default — same token output as ``kimi_k25``)
            - ``"kimi_k26_disable_thinking"``: Kimi K2.6 with thinking disabled
            - ``"kimi_k26_preserve_thinking"``: Kimi K2.6 with thinking enabled and historical ``<think>...</think>`` blocks preserved (HF ``preserve_thinking=true``); use for long-horizon agents / multi-turn RL
            - ``"kimi_k31_pro_max_reasoning"``: Kimi K3.1-Pro with max reasoning effort
            - ``"kimi_k31_pro_high_reasoning"``: Kimi K3.1-Pro with high reasoning effort
            - ``"kimi_k31_pro_low_reasoning"``: Kimi K3.1-Pro with low reasoning effort
            - ``"kimi_k31_pro_disable_thinking"``: Kimi K3.1-Pro with thinking disabled
            - ``"kimi_k31_pro_no_reasoning_effort"``: Kimi K3.1-Pro with thinking and no effort message
            - ``"nemotron3"``: Nemotron-3 with full reasoning
            - ``"nemotron3_low_thinking"``: Nemotron-3 with low-effort reasoning (Super only)
            - ``"nemotron3_disable_thinking"``: Nemotron-3 with reasoning off
            - ``"nemotron3_preserve_thinking"``: Nemotron-3 (Nano/Super) with full reasoning and historical ``<think>...</think>`` blocks preserved (HF ``truncate_history_thinking=false``); use for multi-turn RL / long-horizon agents
            - ``"nemotron3_ultra"``: Nemotron-3 Ultra / 3.5 Lightning / 3.5 Super with full reasoning
            - ``"nemotron3_ultra_disable_thinking"``: Nemotron-3 Ultra / 3.5 Lightning / 3.5 Super with reasoning off
            - ``"nemotron3_ultra_medium_thinking"``: Nemotron-3 Ultra / 3.5 Super with medium-effort reasoning
            - ``"nemotron3_ultra_preserve_thinking"``: Nemotron-3 Ultra / 3.5 Lightning / 3.5 Super with full reasoning and historical ``<think>...</think>`` blocks preserved (HF ``truncate_history_thinking=false``)
            - ``"gpt_oss_no_sysprompt"``: GPT-OSS without system prompt
            - ``"gpt_oss_low_reasoning"``: GPT-OSS with low reasoning
            - ``"gpt_oss_medium_reasoning"``: GPT-OSS with medium reasoning
            - ``"gpt_oss_high_reasoning"``: GPT-OSS with high reasoning
            - ``"tml_v0"``: Inkling models with default high reasoning effort (``0.9``)
            - ``"tml_v0_xhigh_reasoning"``: Inkling models with xhigh reasoning effort (``0.99``)
            - ``"tml_v0_high_reasoning"``: Inkling models with high reasoning effort (``0.9``)
            - ``"tml_v0_medium_reasoning"``: Inkling models with medium reasoning effort (``0.7``)
            - ``"tml_v0_low_reasoning"``: Inkling models with low reasoning effort (``0.2``)
            - Custom renderers registered via ``register_renderer()``
        tokenizer (Tokenizer): The tokenizer to use.
        image_processor (ImageProcessor | None): Required for VL renderers.
        model_name (str | None): Model name for pickle metadata. If None,
            falls back to ``tokenizer.name_or_path``. Provide this explicitly
            when the tokenizer was loaded with a remapped name (e.g., Llama 3
            models).

    Returns:
        Renderer: A Renderer instance configured for the specified format.

    Example::

        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        tokenizer = get_tokenizer("Qwen/Qwen3.5-9B")
        renderer = renderers.get_renderer("qwen3_5", tokenizer)
        prompt = renderer.build_generation_prompt([
            {"role": "user", "content": "Hello!"}
        ])

    Raises:
        RendererError: If the renderer name is unknown or if a VL renderer
            is requested without an image_processor.
    """

    def _stamp_pickle_metadata(renderer: Renderer) -> Renderer:
        """Stamp renderer with metadata needed for pickle support."""
        renderer._renderer_name = name
        renderer._model_name = model_name if model_name is not None else tokenizer.name_or_path
        renderer._has_image_processor = image_processor is not None
        return renderer

    # Check custom registry first
    if (factory := _CUSTOM_RENDERER_REGISTRY.get(name)) is not None:
        return _stamp_pickle_metadata(factory(tokenizer, image_processor))

    # Import renderer classes lazily to avoid circular imports and keep exports minimal
    from tinker_cookbook.renderers.deepseek_v3 import (
        DeepSeekV3DisableThinkingRenderer,
        DeepSeekV3ThinkingRenderer,
    )
    from tinker_cookbook.renderers.deepseek_v4_1 import (
        DeepSeekV4_1DisableThinkingRenderer,
        DeepSeekV4_1LowReasoningRenderer,
        DeepSeekV4_1MaxReasoningRenderer,
        DeepSeekV4_1Renderer,
    )
    from tinker_cookbook.renderers.glm5_3 import (
        Glm5_3HighReasoningRenderer,
        Glm5_3LowReasoningRenderer,
        Glm5_3Renderer,
    )
    from tinker_cookbook.renderers.gpt_oss import GptOssRenderer
    from tinker_cookbook.renderers.inkling2_role_colon import Inkling2RoleColonRenderer
    from tinker_cookbook.renderers.kimi_k2 import KimiK2Renderer
    from tinker_cookbook.renderers.kimi_k25 import KimiK25DisableThinkingRenderer, KimiK25Renderer
    from tinker_cookbook.renderers.kimi_k26 import KimiK26PreserveThinkingRenderer
    from tinker_cookbook.renderers.kimi_k31_pro import KimiK31ProRenderer
    from tinker_cookbook.renderers.llama3 import Llama3Renderer
    from tinker_cookbook.renderers.nemotron3 import (
        Nemotron3DisableThinkingRenderer,
        Nemotron3LowThinkingRenderer,
        Nemotron3PreserveThinkingRenderer,
        Nemotron3Renderer,
        Nemotron3UltraDisableThinkingRenderer,
        Nemotron3UltraMediumThinkingRenderer,
        Nemotron3UltraPreserveThinkingRenderer,
        Nemotron3UltraRenderer,
    )
    from tinker_cookbook.renderers.qwen3 import (
        Qwen3DisableThinkingRenderer,
        Qwen3InstructRenderer,
        Qwen3Renderer,
        Qwen3VLInstructRenderer,
        Qwen3VLRenderer,
    )
    from tinker_cookbook.renderers.qwen3_5 import Qwen3_5DisableThinkingRenderer, Qwen3_5Renderer
    from tinker_cookbook.renderers.qwen3_8 import Qwen3_8DisableThinkingRenderer, Qwen3_8Renderer
    from tinker_cookbook.renderers.qwen4 import Qwen4Renderer
    from tinker_cookbook.renderers.role_colon import RoleColonRenderer
    from tinker_cookbook.renderers.tml_v0 import EFFORT_PRESETS, TmlV0Renderer

    renderer: Renderer
    if name == "role_colon":
        renderer = RoleColonRenderer(tokenizer)
    elif name == "llama3":
        renderer = Llama3Renderer(tokenizer)
    elif name == "qwen3":
        renderer = Qwen3Renderer(tokenizer)
    elif name == "qwen3_vl":
        renderer = Qwen3VLRenderer(tokenizer, image_processor)
    elif name == "qwen3_vl_instruct":
        renderer = Qwen3VLInstructRenderer(tokenizer, image_processor)
    elif name == "qwen3_disable_thinking":
        renderer = Qwen3DisableThinkingRenderer(tokenizer)
    elif name == "qwen3_instruct":
        renderer = Qwen3InstructRenderer(tokenizer)
    elif name == "qwen3_5":
        renderer = Qwen3_5Renderer(tokenizer, image_processor=image_processor)
    elif name == "qwen3_5_disable_thinking":
        renderer = Qwen3_5DisableThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "qwen3_5_preserve_thinking":
        renderer = Qwen3_5Renderer(
            tokenizer, image_processor=image_processor, strip_thinking_from_history=False
        )
    elif name == "qwen3_8_xhigh_reasoning":
        renderer = Qwen3_8Renderer(tokenizer, image_processor=image_processor)
    elif name == "qwen3_8_medium_reasoning":
        renderer = Qwen3_8Renderer(
            tokenizer, image_processor=image_processor, reasoning_effort="medium"
        )
    elif name == "qwen3_8_low_reasoning":
        renderer = Qwen3_8Renderer(
            tokenizer, image_processor=image_processor, reasoning_effort="low"
        )
    elif name == "qwen3_8_disable_thinking":
        renderer = Qwen3_8DisableThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "qwen4_high_reasoning":
        renderer = Qwen4Renderer(tokenizer, reasoning_effort="high")
    elif name == "qwen4_xhigh_reasoning":
        renderer = Qwen4Renderer(tokenizer, reasoning_effort="xhigh")
    elif name == "qwen4_low_reasoning":
        renderer = Qwen4Renderer(tokenizer, reasoning_effort="low")
    elif name == "qwen4_disable_thinking":
        renderer = Qwen4Renderer(tokenizer, support_thinking=False)
    elif name == "qwen4_strip_thinking_history":
        renderer = Qwen4Renderer(tokenizer, strip_thinking_from_history=True)
    elif name == "deepseekv3":
        # Default to non-thinking mode (matches HF template default behavior)
        renderer = DeepSeekV3DisableThinkingRenderer(tokenizer)
    elif name == "deepseekv3_disable_thinking":
        # Alias for backward compatibility
        renderer = DeepSeekV3DisableThinkingRenderer(tokenizer)
    elif name == "deepseekv3_thinking":
        renderer = DeepSeekV3ThinkingRenderer(tokenizer)
    elif name == "deepseekv4_1":
        renderer = DeepSeekV4_1Renderer(tokenizer)
    elif name == "deepseekv4_1_low_reasoning":
        renderer = DeepSeekV4_1LowReasoningRenderer(tokenizer)
    elif name == "deepseekv4_1_max_reasoning":
        renderer = DeepSeekV4_1MaxReasoningRenderer(tokenizer)
    elif name == "deepseekv4_1_disable_thinking":
        renderer = DeepSeekV4_1DisableThinkingRenderer(tokenizer)
    elif name == "deepseekv4_1_preserve_thinking":
        renderer = DeepSeekV4_1Renderer(tokenizer, strip_thinking_from_history=False)
    elif name == "glm5_3_max_reasoning":
        renderer = Glm5_3Renderer(tokenizer)
    elif name == "glm5_3_low_reasoning":
        renderer = Glm5_3LowReasoningRenderer(tokenizer)
    elif name == "glm5_3_high_reasoning":
        renderer = Glm5_3HighReasoningRenderer(tokenizer)
    elif name == "kimi_k2":
        renderer = KimiK2Renderer(tokenizer)
    elif name == "kimi_k25":
        renderer = KimiK25Renderer(tokenizer, image_processor=image_processor)
    elif name == "kimi_k25_disable_thinking":
        renderer = KimiK25DisableThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "kimi_k26":
        renderer = KimiK25Renderer(tokenizer, image_processor=image_processor)
    elif name == "kimi_k26_disable_thinking":
        renderer = KimiK25DisableThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "kimi_k26_preserve_thinking":
        renderer = KimiK26PreserveThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "kimi_k31_pro_max_reasoning":
        renderer = KimiK31ProRenderer(tokenizer, reasoning_effort="max")
    elif name == "kimi_k31_pro_high_reasoning":
        renderer = KimiK31ProRenderer(tokenizer, reasoning_effort="high")
    elif name == "kimi_k31_pro_low_reasoning":
        renderer = KimiK31ProRenderer(tokenizer, reasoning_effort="low")
    elif name == "kimi_k31_pro_disable_thinking":
        renderer = KimiK31ProRenderer(tokenizer, support_thinking=False)
    elif name == "kimi_k31_pro_no_reasoning_effort":
        renderer = KimiK31ProRenderer(tokenizer, reasoning_effort=None)
    elif name == "nemotron3":
        renderer = Nemotron3Renderer(tokenizer)
    elif name == "nemotron3_low_thinking":
        renderer = Nemotron3LowThinkingRenderer(tokenizer)
    elif name == "nemotron3_disable_thinking":
        renderer = Nemotron3DisableThinkingRenderer(tokenizer)
    elif name == "nemotron3_preserve_thinking":
        renderer = Nemotron3PreserveThinkingRenderer(tokenizer)
    elif name == "nemotron3_ultra":
        renderer = Nemotron3UltraRenderer(tokenizer, image_processor=image_processor)
    elif name == "nemotron3_ultra_disable_thinking":
        renderer = Nemotron3UltraDisableThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "nemotron3_ultra_medium_thinking":
        renderer = Nemotron3UltraMediumThinkingRenderer(tokenizer, image_processor=image_processor)
    elif name == "nemotron3_ultra_preserve_thinking":
        renderer = Nemotron3UltraPreserveThinkingRenderer(
            tokenizer, image_processor=image_processor
        )
    elif name == "gpt_oss_no_sysprompt":
        renderer = GptOssRenderer(tokenizer, use_system_prompt=False)
    elif name == "gpt_oss_low_reasoning":
        renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="low")
    elif name == "gpt_oss_medium_reasoning":
        renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="medium")
    elif name == "gpt_oss_high_reasoning":
        renderer = GptOssRenderer(tokenizer, use_system_prompt=True, reasoning_effort="high")
    elif name == "tml_v0":
        renderer = TmlV0Renderer(tokenizer)
    elif name == "tml_v0_xhigh_reasoning":
        renderer = TmlV0Renderer(tokenizer, default_effort=EFFORT_PRESETS["xhigh"])
    elif name == "tml_v0_high_reasoning":
        renderer = TmlV0Renderer(tokenizer, default_effort=EFFORT_PRESETS["high"])
    elif name == "tml_v0_medium_reasoning":
        renderer = TmlV0Renderer(tokenizer, default_effort=EFFORT_PRESETS["medium"])
    elif name == "tml_v0_low_reasoning":
        renderer = TmlV0Renderer(tokenizer, default_effort=EFFORT_PRESETS["low"])
    elif name == "inkling2_role_colon":
        renderer = Inkling2RoleColonRenderer(tokenizer)
    else:
        raise RendererError(
            f"Unknown renderer: {name}. If this is a custom renderer, please register it via register_renderer()."
        )

    return _stamp_pickle_metadata(renderer)


__all__ = [
    # Types
    "AudioPart",
    "ContentPart",
    "ImagePart",
    "Message",
    "ParseFailureKind",
    "ParseTermination",
    "Role",
    "TextPart",
    "ThinkingPart",
    "ToolCall",
    "ToolSpec",
    "UnparsedToolCall",
    # Streaming types
    "MessageDelta",
    "StreamingMessageHeader",
    "StreamingTextDelta",
    "StreamingThinkingDelta",
    "Utf8TokenDecoder",
    # Renderer base
    "RenderContext",
    "Renderer",
    "TrainOnWhat",
    # Utility functions
    "classify_parse_failure",
    "ensure_text",
    "format_content_as_string",
    "get_text_content",
    "parse_content_blocks",
    # Registry
    "register_renderer",
    "unregister_renderer",
    "get_registered_renderer_names",
    "is_renderer_registered",
    # Factory
    "get_renderer",
]
