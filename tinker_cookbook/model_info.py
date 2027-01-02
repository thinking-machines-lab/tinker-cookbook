"""
This module associates model names with metadata, which helps  training code choose good defaults.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cache

import tml_renderers
from tml_renderers.renderer import Renderer

from tinker_cookbook.exceptions import ConfigurationError
from tinker_cookbook.utils.deprecation import make_deprecated_module_getattr

logger = logging.getLogger(__name__)


@dataclass
class ModelAttributes:
    """Metadata describing a model's organization, version, size, and modalities.

    Attributes:
        organization (str): Model provider (e.g. ``"Qwen"``, ``"deepseek-ai"``).
        version_str (str): Version number string (e.g. ``"3.1"``, ``"2.5"``).
        size_str (str): Human-readable size (e.g. ``"8B"``, ``"72B"``, ``"30B-A3B"``).
        is_chat (bool): Whether this is a chat/instruct-tuned model.
        is_vl (bool): Whether this is a vision-language model.
        is_audio_in (bool): Whether the model accepts audio input.
    """

    organization: str
    version_str: str
    size_str: str
    is_chat: bool
    is_vl: bool = False
    is_audio_in: bool = False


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
        "Qwen3-VL-30B-A3B-Instruct": ModelAttributes(org, "3", "30B-A3B", True, is_vl=True),
        "Qwen3-VL-235B-A22B-Instruct": ModelAttributes(org, "3", "235B-A22B", True, is_vl=True),
        "Qwen3-8B": ModelAttributes(org, "3", "8B", True),
        "Qwen3-32B": ModelAttributes(org, "3", "32B", True),
        "Qwen3-30B-A3B": ModelAttributes(org, "3", "30B-A3B", True),
        "Qwen3-4B-Instruct-2507": ModelAttributes(org, "3", "4B", True),
        "Qwen3-30B-A3B-Instruct-2507": ModelAttributes(org, "3", "30B-A3B", True),
        "Qwen3-235B-A22B-Instruct-2507": ModelAttributes(org, "3", "235B-A22B", True),
        "Qwen3.5-4B": ModelAttributes(org, "3.5", "4B", True, is_vl=True),
        "Qwen3.5-9B": ModelAttributes(org, "3.5", "9B", True, is_vl=True),
        "Qwen3.5-27B": ModelAttributes(org, "3.5", "27B", True, is_vl=True),
        "Qwen3.5-35B-A3B": ModelAttributes(org, "3.5", "35B-A3B", True, is_vl=True),
        "Qwen3.5-397B-A17B": ModelAttributes(org, "3.5", "397B-A17B", True, is_vl=True),
        "Qwen3.6-27B": ModelAttributes(org, "3.6", "27B", True, is_vl=True),
        "Qwen3.6-35B-A3B": ModelAttributes(org, "3.6", "35B-A3B", True, is_vl=True),
        "Qwen3.8-27B": ModelAttributes(org, "3.8", "27B", True, is_vl=True),
        "Qwen4-35B-A3B": ModelAttributes(org, "4", "35B-A3B", True, is_vl=True),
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
        "DeepSeek-V3.1": ModelAttributes(org, "3", "671B-A37B", True),
        # Image support is coming soon.
        "DeepSeek-V4.1-Flash": ModelAttributes(org, "4.1", "552B-A16B", True),
        "DeepSeek-V4.1-Flash-1017": ModelAttributes(org, "4.1", "552B-A16B", True),
        "DeepSeek-V4.1-Flash-1214": ModelAttributes(org, "4.1", "552B-A16B", True),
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
        "gpt-oss-20b": ModelAttributes(org, "1", "21B-A3.6B", True),
        "gpt-oss-120b": ModelAttributes(org, "1", "117B-A5.1B", True),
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
        "Kimi-K2-Thinking": ModelAttributes(org, "K2", "1T-A32B", True),
        "Kimi-K2.5": ModelAttributes(org, "K2.5", "1T-A32B", True, is_vl=True),
        "Kimi-K2.6": ModelAttributes(org, "K2.6", "1T-A32B", True, is_vl=True),
        "Kimi-K3.1-Pro": ModelAttributes(org, "K3.1", "2.8T-A104B", True, is_vl=True),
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
        "GLM-5.3": ModelAttributes(org, "5.3", "744B-A40B", True),
        # Image support is coming soon.
        "GLM-5.3-Flash": ModelAttributes(org, "5.3", "320B-A18B", True),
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
        "NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": ModelAttributes(org, "3", "30B-A3B", True),
        "NVIDIA-Nemotron-3-Super-120B-A12B-BF16": ModelAttributes(org, "3", "120B-A12B", True),
        "NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": ModelAttributes(org, "3", "550B-A55B", True),
        "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": ModelAttributes(org, "3.5", "30B-A3B", True),
        "NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": ModelAttributes(
            org, "3.5", "120B-A12B", True, is_vl=True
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
        "Inkling": ModelAttributes(org, "1", "975B-A41B", True, is_vl=True, is_audio_in=True),
        "Inkling-Small": ModelAttributes(org, "1", "276B-A12B", True, is_vl=True, is_audio_in=True),
        "Inkling-2-Small": ModelAttributes(org, "2", "594B-A17B", True, is_vl=True),
        "Inkling-2-Mini": ModelAttributes(org, "2", "26B-A5B", True, is_vl=True),
        "Inkling-2-Mini-Base": ModelAttributes(org, "2", "26B-A5B", False, is_vl=True),
    }


def is_tml_renderers_model(model_name: str) -> bool:
    """Return whether ``get_tokenizer`` takes the tokenizer from the model's default renderer
    (Inkling, Kimi K3.1-Pro and Qwen4).
    """
    base_model_name = model_name.split(":", 1)[0]
    return base_model_name.startswith(
        ("thinkingmachines/Inkling", "moonshotai/Kimi-K3.1-Pro", "Qwen/Qwen4-")
    )


def get_model_attributes(model_name: str) -> ModelAttributes:
    """Get model metadata by name.

    Args:
        model_name: HuggingFace model identifier (e.g. ``"Qwen/Qwen3.5-9B"``).
            An optional ``:checkpoint`` suffix is stripped before lookup.

    Returns:
        A ModelAttributes instance with organization, size, and modality info.

    Raises:
        ConfigurationError: If the model organization is unknown.
        KeyError: If the model version is not found within its organization.

    Example::

        from tinker_cookbook.model_info import get_model_attributes

        attrs = get_model_attributes("Qwen/Qwen3.5-9B")
        print(attrs.size_str, attrs.is_vl)
    """
    model_name = model_name.split(":", 1)[0]
    if "/" not in model_name:
        raise ValueError(f"Model name must be in 'org/model' format, got {model_name!r}")
    org, model_version_full = model_name.split("/", 1)
    if org == "Qwen":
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
        if model_version_full in get_thinkingmachines_info():
            return get_thinkingmachines_info()[model_version_full]
        # Any ``Inkling*`` id without a table entry is assumed to share modality
        # support, so fall back to defaults rather than raising. Size
        # and version are unknown in that case; use the model version for both.
        return ModelAttributes(
            organization=org,
            version_str=model_version_full,
            size_str=model_version_full,
            is_chat=True,
            is_vl=True,
            is_audio_in=True,
        )
    else:
        raise ConfigurationError(f"Unknown model: {model_name}")


def get_default_renderer(model_name: str) -> Renderer:
    """Return the default renderer for ``model_name``.

    Raises ``ValueError`` for a model with no default.
    """
    return tml_renderers.get_default_renderer(model_name.split(":", 1)[0])


# Deprecated aliases.
__getattr__ = make_deprecated_module_getattr(
    __name__,
    {
        "get_recommended_renderer_name": (
            "tinker_cookbook.renderers._legacy_model_info.get_recommended_renderer_name",
            "0.10.0",
            "Use tinker_cookbook.model_info.get_default_renderer(model_name). It returns a renderer, not a name.",
        ),
        "get_recommended_renderer_names": (
            "tinker_cookbook.renderers._legacy_model_info.get_recommended_renderer_names",
            "0.10.0",
            "Use tinker_cookbook.model_info.get_default_renderer(model_name). It returns the one default renderer, not a list of names.",
        ),
        "warn_if_renderer_not_recommended": (
            "tinker_cookbook.renderers._legacy_model_info.warn_if_renderer_not_recommended",
            "0.10.0",
            "No replacement.",
        ),
    },
)
