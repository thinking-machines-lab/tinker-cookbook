import pytest
import tml_renderers

from tinker_cookbook.model_info import get_default_renderer, get_model_attributes


class TestQwen3_6:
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
    def test_qwen3_8_attributes(self):
        attrs = get_model_attributes("Qwen/Qwen3.8-27B")
        assert attrs.organization == "Qwen"
        assert attrs.version_str == "3.8"
        assert attrs.size_str == "27B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is False


class TestQwen4:
    def test_qwen4_attributes(self):
        attrs = get_model_attributes("Qwen/Qwen4-35B-A3B")
        assert attrs.organization == "Qwen"
        assert attrs.version_str == "4"
        assert attrs.size_str == "35B-A3B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is False


class TestNemotron3:
    def test_lightning_attributes(self):
        model_name = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
        attrs = get_model_attributes(model_name)
        assert attrs.organization == "nvidia"
        assert attrs.version_str == "3.5"
        assert attrs.size_str == "30B-A3B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False

    def test_super_3_5_attributes(self):
        attrs = get_model_attributes(
            "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16:peft:262144"
        )
        assert attrs.is_vl is True

    def test_ultra_attributes(self):
        attrs = get_model_attributes("nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16")
        assert attrs.organization == "nvidia"
        assert attrs.version_str == "3"
        assert attrs.size_str == "550B-A55B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False


class TestDeepSeekV4_1:
    def test_attributes(self):
        attrs = get_model_attributes("deepseek-ai/DeepSeek-V4.1-Flash")
        assert attrs.organization == "deepseek-ai"
        assert attrs.version_str == "4.1"
        assert attrs.size_str == "552B-A16B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False


@pytest.mark.parametrize(
    "model_name",
    ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214"],
)
class TestDeepSeekV4_1FlashCheckpoints:
    def test_attributes(self, model_name):
        attrs = get_model_attributes(model_name)
        assert attrs.organization == "deepseek-ai"
        assert attrs.version_str == "4.1"
        assert attrs.size_str == "552B-A16B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False


class TestGlm5_3:
    def test_glm5_3_attributes(self):
        attrs = get_model_attributes("zai-org/GLM-5.3")
        assert attrs.organization == "zai-org"
        assert attrs.version_str == "5.3"
        assert attrs.size_str == "744B-A40B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False

    def test_glm5_3_flash_attributes(self):
        attrs = get_model_attributes("zai-org/GLM-5.3-Flash")
        assert attrs.organization == "zai-org"
        assert attrs.version_str == "5.3"
        assert attrs.size_str == "320B-A18B"
        assert attrs.is_chat is True
        assert attrs.is_vl is False


class TestKimiK31Pro:
    def test_attributes(self):
        attrs = get_model_attributes("moonshotai/Kimi-K3.1-Pro")
        assert attrs.organization == "moonshotai"
        assert attrs.version_str == "K3.1"
        assert attrs.size_str == "2.8T-A104B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True


class TestInkling:
    """Inkling and Inkling-Small are the only lineup members that take audio input."""

    def test_inkling_attributes(self):
        attrs = get_model_attributes("thinkingmachines/Inkling")
        assert attrs.organization == "thinkingmachines"
        assert attrs.version_str == "1"
        assert attrs.size_str == "975B-A41B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True

    def test_inkling_small_attributes(self):
        attrs = get_model_attributes("thinkingmachines/Inkling-Small")
        assert attrs.organization == "thinkingmachines"
        assert attrs.version_str == "1"
        assert attrs.size_str == "276B-A12B"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True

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

    @pytest.mark.parametrize("suffix", ["", ":peft:262144"])
    def test_inkling_2_mini_base_takes_images(self, suffix: str):
        model_name = "thinkingmachines/Inkling-2-Mini-Base" + suffix
        attrs = get_model_attributes(model_name)
        assert attrs.size_str == "26B-A5B"
        assert not attrs.is_chat
        assert attrs.is_vl
        assert not attrs.is_audio_in

    def test_untabled_inkling_id_falls_back_to_prefix_defaults(self):
        """An Inkling id with no table entry still resolves, so a later addition
        to the lineup works before it is tabled instead of raising.
        """
        attrs = get_model_attributes("thinkingmachines/Inkling-Untabled")
        assert attrs.organization == "thinkingmachines"
        assert attrs.is_chat is True
        assert attrs.is_vl is True
        assert attrs.is_audio_in is True


def test_default_renderer_accepts_a_served_model_name():
    served = get_default_renderer("Qwen/Qwen3.6-27B:peft:262144")

    assert served == tml_renderers.get_default_renderer("Qwen/Qwen3.6-27B")
