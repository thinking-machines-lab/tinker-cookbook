"""
This module associates model names with metadata, which helps  training code choose good defaults.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache

from tinker_cookbook.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

# Common renderer tuples, defined once to reduce repetition.
# Tuples (not lists) because these are shared across ModelAttributes instances
# — a mutable list would risk silent cross-model corruption if mutated.
_LLAMA3 = ("llama3",)
_ROLE_COLON = ("role_colon",)
_INKLING2_ROLE_COLON = ("inkling2_role_colon",)
_QWEN3 = ("qwen3", "qwen3_disable_thinking")
_QWEN3_INSTRUCT = ("qwen3_instruct",)
_QWEN3_VL = ("qwen3_vl",)
_QWEN3_VL_INSTRUCT = ("qwen3_vl_instruct",)
_QWEN3_5 = ("qwen3_5", "qwen3_5_disable_thinking", "qwen3_5_preserve_thinking")
_QWEN3_8 = (
    "qwen3_8_xhigh_reasoning",
    "qwen3_8_disable_thinking",
    "qwen3_8_medium_reasoning",
    "qwen3_8_low_reasoning",
)
_QWEN4 = (
    "qwen4_high_reasoning",
    "qwen4_xhigh_reasoning",
    "qwen4_low_reasoning",
    "qwen4_disable_thinking",
    "qwen4_strip_thinking_history",
)
_DEEPSEEKV3 = ("deepseekv3", "deepseekv3_thinking")
_DEEPSEEKV4_1 = (
    "deepseekv4_1",
    "deepseekv4_1_low_reasoning",
    "deepseekv4_1_max_reasoning",
    "deepseekv4_1_disable_thinking",
    "deepseekv4_1_preserve_thinking",
)
_GPT_OSS = ("gpt_oss_no_sysprompt", "gpt_oss_medium_reasoning")
_KIMI_K2 = ("kimi_k2",)
_KIMI_K25 = ("kimi_k25", "kimi_k25_disable_thinking")
_KIMI_K26 = ("kimi_k26", "kimi_k26_disable_thinking", "kimi_k26_preserve_thinking")
_KIMI_K31_PRO = (
    "kimi_k31_pro_max_reasoning",
    "kimi_k31_pro_high_reasoning",
    "kimi_k31_pro_low_reasoning",
    "kimi_k31_pro_disable_thinking",
    "kimi_k31_pro_no_reasoning_effort",
)
_GLM5_3 = ("glm5_3_max_reasoning", "glm5_3_low_reasoning", "glm5_3_high_reasoning")
_NEMOTRON3 = ("nemotron3", "nemotron3_disable_thinking", "nemotron3_preserve_thinking")
_NEMOTRON3_SUPER = _NEMOTRON3 + ("nemotron3_low_thinking",)
_NEMOTRON3_ULTRA = (
    "nemotron3_ultra",
    "nemotron3_ultra_disable_thinking",
    "nemotron3_ultra_medium_thinking",
    "nemotron3_ultra_preserve_thinking",
)
_NEMOTRON3_LIGHTNING = (
    "nemotron3_ultra",
    "nemotron3_ultra_disable_thinking",
    "nemotron3_ultra_preserve_thinking",
)
_TML_V0 = (
    "tml_v0",
    "tml_v0_xhigh_reasoning",
    "tml_v0_high_reasoning",
    "tml_v0_medium_reasoning",
    "tml_v0_low_reasoning",
)


@dataclass
class ModelAttributes:
    """Metadata describing a model's organization, version, size, and recommended renderers.

    Attributes:
        organization (str): Model provider (e.g. ``"meta-llama"``, ``"Qwen"``).
        version_str (str): Version number string (e.g. ``"3.1"``, ``"2.5"``).
        size_str (str): Human-readable size (e.g. ``"8B"``, ``"72B"``, ``"30B-A3B"``).
        is_chat (bool): Whether this is a chat/instruct-tuned model.
        recommended_renderers (tuple[str, ...]): Renderer names compatible with
            this model, ordered by recommendation (first is most recommended).
        is_vl (bool): Whether this is a vision-language model.
        is_audio_in (bool): Whether the model accepts audio input.
    """

    organization: str
    version_str: str
    size_str: str
    is_chat: bool
    recommended_renderers: tuple[str, ...]
    is_vl: bool = False
    is_audio_in: bool = False


@cache
def get_llama_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported Meta Llama models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"Llama-3.1-8B-Instruct"``) to its attributes.
    """
    org = "meta-llama"
    return {
        "Llama-3.1-8B-Instruct": ModelAttributes(org, "3.1", "8B", True, _LLAMA3),
        "Llama-3.2-1B": ModelAttributes(org, "3.2", "1B", False, _ROLE_COLON),
        "Llama-3.2-3B": ModelAttributes(org, "3.2", "3B", False, _ROLE_COLON),
        "Llama-3.1-8B": ModelAttributes(org, "3.1", "8B", False, _ROLE_COLON),
        "Llama-3.1-70B": ModelAttributes(org, "3.1", "70B", False, _ROLE_COLON),
        "Llama-3.3-70B-Instruct": ModelAttributes(org, "3.3", "70B", True, _LLAMA3),
    }


@cache
def get_qwen_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported Qwen models.

    Includes Qwen3, Qwen3-VL (vision-language), and Qwen3.5 variants.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"Qwen3-8B"``) to its attributes.
    """
    org = "Qwen"
    return {
        "Qwen3-VL-30B-A3B-Instruct": ModelAttributes(
            org, "3", "30B-A3B", True, _QWEN3_VL_INSTRUCT, is_vl=True
        ),
        "Qwen3-VL-235B-A22B-Instruct": ModelAttributes(
            org, "3", "235B-A22B", True, _QWEN3_VL_INSTRUCT, is_vl=True
        ),
        "Qwen3-8B-Base": ModelAttributes(org, "3", "8B", False, _ROLE_COLON),
        "Qwen3-30B-A3B-Base": ModelAttributes(org, "3", "30B-A3B", False, _ROLE_COLON),
        "Qwen3-8B": ModelAttributes(org, "3", "8B", True, _QWEN3),
        "Qwen3-32B": ModelAttributes(org, "3", "32B", True, _QWEN3),
        "Qwen3-30B-A3B": ModelAttributes(org, "3", "30B-A3B", True, _QWEN3),
        "Qwen3-4B-Instruct-2507": ModelAttributes(org, "3", "4B", True, _QWEN3_INSTRUCT),
        "Qwen3-30B-A3B-Instruct-2507": ModelAttributes(org, "3", "30B-A3B", True, _QWEN3_INSTRUCT),
        "Qwen3-235B-A22B-Instruct-2507": ModelAttributes(
            org, "3", "235B-A22B", True, _QWEN3_INSTRUCT
        ),
        "Qwen3.5-4B": ModelAttributes(org, "3.5", "4B", True, _QWEN3_5, is_vl=True),
        "Qwen3.5-9B": ModelAttributes(org, "3.5", "9B", True, _QWEN3_5, is_vl=True),
        "Qwen3.5-9B-Base": ModelAttributes(org, "3.5", "9B", False, _ROLE_COLON, is_vl=True),
        "Qwen3.5-27B": ModelAttributes(org, "3.5", "27B", True, _QWEN3_5, is_vl=True),
        "Qwen3.5-35B-A3B": ModelAttributes(org, "3.5", "35B-A3B", True, _QWEN3_5, is_vl=True),
        "Qwen3.5-35B-A3B-Base": ModelAttributes(
            org, "3.5", "35B-A3B", False, _ROLE_COLON, is_vl=True
        ),
        "Qwen3.5-397B-A17B": ModelAttributes(org, "3.5", "397B-A17B", True, _QWEN3_5, is_vl=True),
        # Qwen3.6 reuses the Qwen3.5 renderer: identical tokenizer, special tokens,
        # preprocessor, and chat template (same qwen3_5 / qwen3_5_moe model_type),
        # so renderer/merge/export code paths are shared.
        "Qwen3.6-27B": ModelAttributes(org, "3.6", "27B", True, _QWEN3_5, is_vl=True),
        "Qwen3.6-35B-A3B": ModelAttributes(org, "3.6", "35B-A3B", True, _QWEN3_5, is_vl=True),
        # Qwen3.8 keeps Qwen3.5/3.6's tokenizer, special tokens, and preprocessor, but
        # its chat template adds reasoning-effort instructions and preserves thinking
        # in history by default, so it gets its own qwen3_8 renderer family.
        "Qwen3.8-27B": ModelAttributes(org, "3.8", "27B", True, _QWEN3_8, is_vl=True),
        # Qwen4 has a new chat format (effort as its own system turn, one tool turn per
        # result), so it renders through tml-renderers instead of the qwen3_5 renderer.
        "Qwen4-35B-A3B": ModelAttributes(org, "4", "35B-A3B", True, _QWEN4, is_vl=True),
    }


@cache
def get_deepseek_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported DeepSeek models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"DeepSeek-V3.1"``) to its attributes.
    """
    org = "deepseek-ai"
    return {
        "DeepSeek-V3.1": ModelAttributes(org, "3", "671B-A37B", True, _DEEPSEEKV3),
        "DeepSeek-V3.1-Base": ModelAttributes(org, "3", "671B-A37B", False, _ROLE_COLON),
        # Image support is coming soon.
        "DeepSeek-V4.1-Flash": ModelAttributes(org, "4.1", "552B-A16B", True, _DEEPSEEKV4_1),
        "DeepSeek-V4.1-Flash-1017": ModelAttributes(org, "4.1", "552B-A16B", True, _DEEPSEEKV4_1),
        "DeepSeek-V4.1-Flash-1214": ModelAttributes(org, "4.1", "552B-A16B", True, _DEEPSEEKV4_1),
    }


@cache
def get_gpt_oss_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported GPT-OSS models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"gpt-oss-20b"``) to its attributes.
    """
    org = "openai"
    return {
        "gpt-oss-20b": ModelAttributes(org, "1", "21B-A3.6B", True, _GPT_OSS),
        "gpt-oss-120b": ModelAttributes(org, "1", "117B-A5.1B", True, _GPT_OSS),
    }


@cache
def get_moonshot_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported Moonshot/Kimi models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"Kimi-K2-Thinking"``) to its attributes.
    """
    org = "moonshotai"
    return {
        "Kimi-K2-Thinking": ModelAttributes(org, "K2", "1T-A32B", True, _KIMI_K2),
        "Kimi-K2.5": ModelAttributes(org, "K2.5", "1T-A32B", True, _KIMI_K25, is_vl=True),
        "Kimi-K2.6": ModelAttributes(org, "K2.6", "1T-A32B", True, _KIMI_K26, is_vl=True),
        "Kimi-K3.1-Pro": ModelAttributes(
            org, "K3.1", "2.8T-A104B", True, _KIMI_K31_PRO, is_vl=True
        ),
    }


@cache
def get_zai_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported Z.ai GLM models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"GLM-5.3"``) to its attributes.
    """
    org = "zai-org"
    return {
        "GLM-5.3": ModelAttributes(org, "5.3", "744B-A40B", True, _GLM5_3),
        # Image support is coming soon.
        "GLM-5.3-Flash": ModelAttributes(org, "5.3", "320B-A18B", True, _GLM5_3),
    }


@cache
def get_nvidia_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported NVIDIA Nemotron models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"``) to its attributes.
    """
    org = "nvidia"
    return {
        "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": ModelAttributes(
            org, "3", "30B-A3B", True, _NEMOTRON3
        ),
        "NVIDIA-Nemotron-3-Super-120B-A12B-BF16": ModelAttributes(
            org, "3", "120B-A12B", True, _NEMOTRON3_SUPER
        ),
        "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": ModelAttributes(
            org, "3", "550B-A55B", True, _NEMOTRON3_ULTRA
        ),
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ModelAttributes(
            org, "3.5", "30B-A3B", True, _NEMOTRON3_LIGHTNING
        ),
        "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": ModelAttributes(
            org, "3.5", "120B-A12B", True, _NEMOTRON3_ULTRA, is_vl=True
        ),
    }


@cache
def get_thinkingmachines_info() -> dict[str, ModelAttributes]:
    """Return model attributes for all supported Thinking Machines Inkling models.

    Returns:
        dict[str, ModelAttributes]: Mapping from model version name
            (e.g. ``"Inkling-Small"``) to its attributes.
    """
    org = "thinkingmachines"
    return {
        "Inkling": ModelAttributes(
            org, "1", "975B-A41B", True, _TML_V0, is_vl=True, is_audio_in=True
        ),
        "Inkling-Small": ModelAttributes(
            org, "1", "276B-A12B", True, _TML_V0, is_vl=True, is_audio_in=True
        ),
        "Inkling-2-Small": ModelAttributes(org, "2", "594B-A17B", True, _TML_V0, is_vl=True),
        "Inkling-2-Mini": ModelAttributes(org, "2", "26B-A5B", True, _TML_V0, is_vl=True),
        "Inkling-2-Mini-Base": ModelAttributes(org, "2", "26B-A5B", False, _INKLING2_ROLE_COLON),
    }


def get_model_attributes(model_name: str) -> ModelAttributes:
    """Get model metadata by name.

    Args:
        model_name: HuggingFace model identifier (e.g. ``"Qwen/Qwen3.5-9B"``).
            An optional ``:checkpoint`` suffix is stripped before lookup.

    Returns:
        A ModelAttributes instance with organization, size, and renderer info.

    Raises:
        ConfigurationError: If the model organization is unknown.
        KeyError: If the model version is not found within its organization.

    Example::

        from tinker_cookbook.model_info import get_model_attributes

        attrs = get_model_attributes("Qwen/Qwen3.5-9B")
        print(attrs.size_str, attrs.recommended_renderers)
    """
    model_name = model_name.split(":", 1)[0]
    if "/" not in model_name:
        raise ValueError(f"Model name must be in 'org/model' format, got {model_name!r}")
    org, model_version_full = model_name.split("/", 1)
    if org == "meta-llama":
        return get_llama_info()[model_version_full]
    elif org == "Qwen":
        return get_qwen_info()[model_version_full]
    elif org == "deepseek-ai":
        return get_deepseek_info()[model_version_full]
    elif org == "openai":
        return get_gpt_oss_info()[model_version_full]
    elif org == "moonshotai":
        return get_moonshot_info()[model_version_full]
    elif org == "zai-org":
        return get_zai_info()[model_version_full]
    elif org == "nvidia":
        return get_nvidia_info()[model_version_full]
    elif model_name.startswith("thinkingmachines/Inkling"):
        # Inkling models are rendered by the standalone tml-renderers package.
        if model_version_full in get_thinkingmachines_info():
            return get_thinkingmachines_info()[model_version_full]
        # Any ``Inkling*`` id without a table entry is assumed to share the renderer
        # and modality support, so fall back to defaults rather than raising. Size
        # and version are unknown in that case; use the model version for both.
        return ModelAttributes(
            organization=org,
            version_str=model_version_full,
            size_str=model_version_full,
            is_chat=True,
            recommended_renderers=_TML_V0,
            is_vl=True,
            is_audio_in=True,
        )
    else:
        raise ConfigurationError(f"Unknown model: {model_name}")


def get_recommended_renderer_names(model_name: str) -> list[str]:
    """Return a list of renderers that are designed for the model.

    Used so we can emit a warning if you use a non-recommended renderer.
    The first result is the most recommended renderer for the model.

    Args:
        model_name (str): HuggingFace model identifier
            (e.g. ``"Qwen/Qwen3.5-9B"``).

    Returns:
        list[str]: Renderer names ordered by recommendation (most
            recommended first).
    """
    return list(get_model_attributes(model_name).recommended_renderers)


def get_recommended_renderer_name(model_name: str) -> str:
    """Return the most recommended renderer for the model.

    Args:
        model_name (str): HuggingFace model identifier
            (e.g. ``"Qwen/Qwen3.5-9B"``).

    Returns:
        str: The top recommended renderer name for this model.
    """
    return get_recommended_renderer_names(model_name)[0]


def warn_if_renderer_not_recommended(model_name: str, renderer_name: str | None) -> None:
    """Log a warning if ``renderer_name`` is not recommended for ``model_name``.

    Silently returns if ``renderer_name`` is ``None`` (caller is using the
    default) or if ``model_name`` is not in the model registry.

    Args:
        model_name (str): HuggingFace model identifier.
        renderer_name (str | None): Renderer name to check, or ``None`` to skip.
    """
    if renderer_name is None:
        return
    try:
        recommended = get_recommended_renderer_names(model_name)
    except (ConfigurationError, KeyError, ValueError):
        # Unknown model — nothing to validate against.
        return
    if renderer_name not in recommended:
        logger.warning(
            "Renderer %r is not recommended for model %r. "
            "Recommended renderer(s): %s. "
            "Using an incompatible renderer can silently degrade training quality "
            "(e.g., prefilling tokens the model was never trained on).",
            renderer_name,
            model_name,
            ", ".join(repr(r) for r in recommended),
        )
