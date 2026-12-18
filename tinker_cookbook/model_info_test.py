import logging

import pytest

from tinker_cookbook.model_info import (
    get_model_attributes,
    get_recommended_renderer_name,
    get_recommended_renderer_names,
    warn_if_renderer_not_recommended,
)


class TestQwen3_6:
    """Qwen3.6 models are architecturally identical to their Qwen3.5
    counterparts (same tokenizer, chat template, and ``qwen3_5`` /
    ``qwen3_5_moe`` model_type) and therefore reuse the qwen3_5 renderer."""

    @pytest.mark.parametrize("size_str", ["27B", "35B-A3B"])
    def test_qwen3_6_uses_qwen3_5_renderer(self, size_str: str):
        assert get_recommended_renderer_name(f"Qwen/Qwen3.6-{size_str}") == "qwen3_5"

    @pytest.mark.parametrize("size_str", ["27B", "35B-A3B"])
    def test_qwen3_6_attributes(self, size_str: str):
        attrs = get_model_attributes(f"Qwen/Qwen3.6-{size_str}")
        assert attrs.organization == "Qwen"
        assert attrs.version_str == "3.6"
        assert attrs.size_str == size_str
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is False


class TestQwen3_8:
    """Qwen3.8 keeps the Qwen3.5/3.6 tokenizer and preprocessor but has its own
    chat template (reasoning-effort instructions, preserve-thinking default), so
    it gets the dedicated qwen3_8 renderer family."""

    def test_qwen3_8_uses_qwen3_8_renderer(self):
        assert get_recommended_renderer_name("Qwen/Qwen3.8-27B") == "qwen3_8_xhigh_reasoning"

    def test_qwen3_8_recommended_renderers(self):
        names = get_recommended_renderer_names("Qwen/Qwen3.8-27B")
        assert "qwen3_8_disable_thinking" in names
        assert "qwen3_8_medium_reasoning" in names
        assert "qwen3_8_low_reasoning" in names

    def test_qwen3_8_attributes(self):
        attrs = get_model_attributes("Qwen/Qwen3.8-27B")
        assert attrs.organization == "Qwen"
        assert attrs.version_str == "3.8"
        assert attrs.size_str == "27B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is False


class TestQwen4:
    """Qwen4 has its own chat format, so it must not get the qwen3_5 renderer."""

    @pytest.mark.parametrize("suffix", ["", ":peft:262144"])
    def test_qwen4_uses_qwen4_renderers(self, suffix: str):
        assert get_recommended_renderer_names("Qwen/Qwen4-35B-A3B" + suffix) == [
            "qwen4_high_reasoning",
            "qwen4_xhigh_reasoning",
            "qwen4_low_reasoning",
            "qwen4_disable_thinking",
            "qwen4_strip_thinking_history",
        ]

    def test_qwen4_attributes(self):
        attrs = get_model_attributes("Qwen/Qwen4-35B-A3B")
        assert attrs.organization == "Qwen"
        assert attrs.version_str == "4"
        assert attrs.size_str == "35B-A3B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is False


class TestNemotron3:
    def test_lightning_uses_ultra_format_renderer(self):
        assert (
            get_recommended_renderer_name("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16")
            == "nemotron3_ultra"
        )

    def test_lightning_peft_suffix_uses_ultra_format_renderer(self):
        assert (
            get_recommended_renderer_name(
                "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:peft:262144"
            )
            == "nemotron3_ultra"
        )

    def test_lightning_attributes(self):
        model_name = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
        attrs = get_model_attributes(model_name)
        assert attrs.organization == "nvidia"
        assert attrs.version_str == "3.5"
        assert attrs.size_str == "30B-A3B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names(model_name) == [
            "nemotron3_ultra",
            "nemotron3_ultra_disable_thinking",
            "nemotron3_ultra_preserve_thinking",
        ]

    def test_super_3_5_attributes(self):
        attrs = get_model_attributes(
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16:peft:262144"
        )
        assert attrs.is_vl is True
        assert get_recommended_renderer_names(
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
        ) == [
            "nemotron3_ultra",
            "nemotron3_ultra_disable_thinking",
            "nemotron3_ultra_medium_thinking",
            "nemotron3_ultra_preserve_thinking",
        ]

    def test_ultra_uses_nemotron3_ultra_renderer(self):
        assert (
            get_recommended_renderer_name("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16")
            == "nemotron3_ultra"
        )

    def test_ultra_peft_suffix_uses_nemotron3_ultra_renderer(self):
        assert (
            get_recommended_renderer_name(
                "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16:peft:262144"
            )
            == "nemotron3_ultra"
        )

    def test_ultra_attributes(self):
        attrs = get_model_attributes("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16")
        assert attrs.organization == "nvidia"
        assert attrs.version_str == "3"
        assert attrs.size_str == "550B-A55B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16") == [
            "nemotron3_ultra",
            "nemotron3_ultra_disable_thinking",
            "nemotron3_ultra_medium_thinking",
            "nemotron3_ultra_preserve_thinking",
        ]


class TestDeepSeekV4_1:
    def test_peft_suffix_uses_deepseekv4_1_renderer(self):
        assert (
            get_recommended_renderer_name("deepseek-ai/DeepSeek-V4.1-Flash:peft:262144")
            == "deepseekv4_1"
        )

    def test_attributes(self):
        attrs = get_model_attributes("deepseek-ai/DeepSeek-V4.1-Flash")
        assert attrs.organization == "deepseek-ai"
        assert attrs.version_str == "4.1"
        assert attrs.size_str == "552B-A16B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names("deepseek-ai/DeepSeek-V4.1-Flash") == [
            "deepseekv4_1",
            "deepseekv4_1_low_reasoning",
            "deepseekv4_1_max_reasoning",
            "deepseekv4_1_disable_thinking",
            "deepseekv4_1_preserve_thinking",
        ]


@pytest.mark.parametrize(
    "model_name",
    ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214"],
)
class TestDeepSeekV4_1FlashCheckpoints:
    def test_peft_suffix_uses_deepseekv4_1_renderer(self, model_name):
        assert get_recommended_renderer_name(f"{model_name}:peft:262144") == "deepseekv4_1"

    def test_attributes(self, model_name):
        attrs = get_model_attributes(model_name)
        assert attrs.organization == "deepseek-ai"
        assert attrs.version_str == "4.1"
        assert attrs.size_str == "552B-A16B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names(model_name) == [
            "deepseekv4_1",
            "deepseekv4_1_low_reasoning",
            "deepseekv4_1_max_reasoning",
            "deepseekv4_1_disable_thinking",
            "deepseekv4_1_preserve_thinking",
        ]


class TestDeepSeekV4_1Flash1214:
    def test_peft_suffix_uses_deepseekv4_1_renderer(self):
        assert (
            get_recommended_renderer_name("deepseek-ai/DeepSeek-V4.1-Flash-1214:peft:262144")
            == "deepseekv4_1"
        )

    def test_attributes(self):
        attrs = get_model_attributes("deepseek-ai/DeepSeek-V4.1-Flash-1214")
        assert attrs.organization == "deepseek-ai"
        assert attrs.version_str == "4.1"
        assert attrs.size_str == "552B-A16B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names("deepseek-ai/DeepSeek-V4.1-Flash-1214") == [
            "deepseekv4_1",
            "deepseekv4_1_low_reasoning",
            "deepseekv4_1_max_reasoning",
            "deepseekv4_1_disable_thinking",
            "deepseekv4_1_preserve_thinking",
        ]


class TestGlm5_3:
    def test_glm5_3_uses_glm5_3_renderer(self):
        assert get_recommended_renderer_name("zai-org/GLM-5.3") == "glm5_3_max_reasoning"

    def test_glm5_3_peft_suffix_uses_glm5_3_renderer(self):
        assert (
            get_recommended_renderer_name("zai-org/GLM-5.3:peft:262144") == "glm5_3_max_reasoning"
        )

    def test_glm5_3_attributes(self):
        attrs = get_model_attributes("zai-org/GLM-5.3")
        assert attrs.organization == "zai-org"
        assert attrs.version_str == "5.3"
        assert attrs.size_str == "744B-A40B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names("zai-org/GLM-5.3") == [
            "glm5_3_max_reasoning",
            "glm5_3_low_reasoning",
            "glm5_3_high_reasoning",
        ]

    def test_glm5_3_flash_peft_suffix_uses_glm5_3_renderer(self):
        assert (
            get_recommended_renderer_name("zai-org/GLM-5.3-Flash:peft:262144")
            == "glm5_3_max_reasoning"
        )

    def test_glm5_3_flash_attributes(self):
        attrs = get_model_attributes("zai-org/GLM-5.3-Flash")
        assert attrs.organization == "zai-org"
        assert attrs.version_str == "5.3"
        assert attrs.size_str == "320B-A18B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False
        assert get_recommended_renderer_names("zai-org/GLM-5.3-Flash") == [
            "glm5_3_max_reasoning",
            "glm5_3_low_reasoning",
            "glm5_3_high_reasoning",
        ]


class TestKimiK31Pro:
    def test_peft_suffix_uses_kimi_k31_pro_renderer(self):
        assert get_recommended_renderer_name(
            "moonshotai/Kimi-K3.1-Pro:peft:262144"
        ) == get_recommended_renderer_name("moonshotai/Kimi-K3.1-Pro")

    def test_attributes(self):
        attrs = get_model_attributes("moonshotai/Kimi-K3.1-Pro")
        assert attrs.organization == "moonshotai"
        assert attrs.version_str == "K3.1"
        assert attrs.size_str == "2.8T-A104B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert get_recommended_renderer_names("moonshotai/Kimi-K3.1-Pro") == [
            "kimi_k31_pro_max_reasoning",
            "kimi_k31_pro_high_reasoning",
            "kimi_k31_pro_low_reasoning",
            "kimi_k31_pro_disable_thinking",
            "kimi_k31_pro_no_reasoning_effort",
        ]


class TestInkling:
    """Inkling models are rendered by the standalone tml-renderers package rather
    than a cookbook renderer, and are the only lineup members taking audio input."""

    def test_inkling_uses_tml_v0_renderer(self):
        assert get_recommended_renderer_name("thinkingmachines/Inkling") == "tml_v0"

    def test_inkling_peft_suffix_uses_tml_v0_renderer(self):
        assert get_recommended_renderer_name("thinkingmachines/Inkling:peft:262144") == "tml_v0"

    def test_inkling_attributes(self):
        attrs = get_model_attributes("thinkingmachines/Inkling")
        assert attrs.organization == "thinkingmachines"
        assert attrs.version_str == "1"
        assert attrs.size_str == "975B-A41B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True
        assert get_recommended_renderer_names("thinkingmachines/Inkling") == [
            "tml_v0",
        ]

    def test_inkling_small_uses_tml_v0_renderer(self):
        assert get_recommended_renderer_name("thinkingmachines/Inkling-Small") == "tml_v0"

    def test_inkling_small_peft_suffix_uses_tml_v0_renderer(self):
        assert (
            get_recommended_renderer_name("thinkingmachines/Inkling-Small:peft:262144") == "tml_v0"
        )

    def test_inkling_small_attributes(self):
        attrs = get_model_attributes("thinkingmachines/Inkling-Small")
        assert attrs.organization == "thinkingmachines"
        assert attrs.version_str == "1"
        assert attrs.size_str == "276B-A12B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True
        assert get_recommended_renderer_names("thinkingmachines/Inkling-Small") == [
            "tml_v0",
        ]

    @pytest.mark.parametrize("suffix", ["", ":peft:262144"])
    @pytest.mark.parametrize(
        ("base_model", "size_str"),
        [
            ("thinkingmachines/Inkling-2-Small", "594B-A17B"),
            ("thinkingmachines/Inkling-2-Mini", "26B-A5B"),
        ],
    )
    def test_inkling_2_capabilities(self, base_model: str, size_str: str, suffix: str):
        attrs = get_model_attributes(base_model + suffix)
        assert attrs.version_str == "2"
        assert attrs.size_str == size_str
        assert attrs.is_chat and attrs.is_vl
        assert not attrs.is_audio_in
        assert get_recommended_renderer_name(base_model + suffix) == "tml_v0"

    @pytest.mark.parametrize("suffix", ["", ":peft:262144"])
    def test_inkling_2_mini_base_is_text_only_inkling2_role_colon(self, suffix: str):
        model_name = "thinkingmachines/Inkling-2-Mini-Base" + suffix
        attrs = get_model_attributes(model_name)
        assert attrs.size_str == "26B-A5B"
        assert not attrs.is_chat
        assert not attrs.is_vl
        assert not attrs.is_audio_in
        assert get_recommended_renderer_names(model_name) == ["inkling2_role_colon"]

    def test_untabled_inkling_id_falls_back_to_prefix_defaults(self):
        """An Inkling id with no table entry still resolves, so a later addition
        to the lineup works before it is tabled instead of raising.
        """
        attrs = get_model_attributes("thinkingmachines/Inkling-Untabled")
        assert attrs.organization == "thinkingmachines"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True
        assert get_recommended_renderer_names("thinkingmachines/Inkling-Untabled") == [
            "tml_v0",
        ]


class TestWarnIfRendererNotRecommended:
    def test_no_warning_when_renderer_is_none(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("Qwen/Qwen3.5-4B", None)
        assert caplog.text == ""

    def test_no_warning_when_renderer_is_recommended(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("Qwen/Qwen3.5-4B", "qwen3_5")
        assert caplog.text == ""

    def test_warning_when_renderer_not_recommended(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("Qwen/Qwen3.5-4B", "qwen3_disable_thinking")
        assert "not recommended" in caplog.text
        assert "qwen3_disable_thinking" in caplog.text
        assert "qwen3_5" in caplog.text

    def test_no_warning_for_unknown_model(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("unknown/model", "qwen3")
        assert caplog.text == ""

    def test_warning_for_thinking_renderer_on_thinking_model_alt(
        self, caplog: pytest.LogCaptureFixture
    ):
        """qwen3_disable_thinking is valid for Qwen3-8B (a thinking model)."""
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("Qwen/Qwen3-8B", "qwen3_disable_thinking")
        assert caplog.text == ""

    def test_warning_for_wrong_family(self, caplog: pytest.LogCaptureFixture):
        """llama3 renderer is not recommended for a Qwen model."""
        with caplog.at_level(logging.WARNING):
            warn_if_renderer_not_recommended("Qwen/Qwen3-8B", "llama3")
        assert "not recommended" in caplog.text
