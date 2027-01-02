from unittest.mock import MagicMock, patch

import pytest
from tml_renderers import tokenizers

from tinker_cookbook import model_info, tokenizer_utils
from tinker_cookbook.tokenizer_utils import _get_hf_tokenizer


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    """Clear the lru_cache between tests so env var changes take effect."""
    _get_hf_tokenizer.cache_clear()


@pytest.mark.parametrize(
    "model_name,revision",
    [
        ("moonshotai/Kimi-K2-Thinking", "a51ccc050d73dab088bf7b0e2dd9b30ae85a4e55"),
        ("moonshotai/Kimi-K2.5", "2426b45b6af0da48d0dcce71bbce6225e5c73adc"),
        ("moonshotai/Kimi-K2.6", "b5aabbfb20227ed42becbf5541dbffd213942c58"),
    ],
)
@patch("transformers.dynamic_module_utils.get_class_from_dynamic_module")
@patch("transformers.models.auto.tokenization_auto.AutoTokenizer")
def test_kimi_loads_custom_class_directly(
    mock_auto: MagicMock,
    mock_get_class: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    revision: str,
) -> None:
    """Kimi K2 models load the custom TikTokenTokenizer directly at the pinned
    revision, bypassing AutoTokenizer (which fails on some transformers releases)."""
    monkeypatch.delenv("HF_TRUST_REMOTE_CODE", raising=False)
    _get_hf_tokenizer(model_name)
    mock_get_class.assert_called_once_with(
        "tokenization_kimi.TikTokenTokenizer", model_name, revision=revision
    )
    mock_get_class.return_value.from_pretrained.assert_called_once_with(
        model_name, revision=revision
    )
    mock_auto.from_pretrained.assert_not_called()


@patch("transformers.models.auto.tokenization_auto.AutoTokenizer")
def test_no_trust_remote_code_by_default(
    mock_auto: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without env var, generic models should NOT get trust_remote_code."""
    monkeypatch.delenv("HF_TRUST_REMOTE_CODE", raising=False)
    _get_hf_tokenizer("some-org/some-model")
    mock_auto.from_pretrained.assert_called_once_with(
        "some-org/some-model",
    )


@pytest.mark.parametrize("env_value", ["1", "true", "TRUE", "yes", "Yes"])
@patch("transformers.models.auto.tokenization_auto.AutoTokenizer")
def test_env_var_enables_trust_remote_code(
    mock_auto: MagicMock, monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    """HF_TRUST_REMOTE_CODE env var should enable trust_remote_code for any model."""
    monkeypatch.setenv("HF_TRUST_REMOTE_CODE", env_value)
    _get_hf_tokenizer("some-org/some-model")
    mock_auto.from_pretrained.assert_called_once_with(
        "some-org/some-model",
        trust_remote_code=True,
    )


@pytest.mark.parametrize("env_value", ["0", "false", "no", ""])
@patch("transformers.models.auto.tokenization_auto.AutoTokenizer")
def test_env_var_falsy_values_do_not_enable(
    mock_auto: MagicMock, monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    """Falsy values for HF_TRUST_REMOTE_CODE should not enable trust_remote_code."""
    monkeypatch.setenv("HF_TRUST_REMOTE_CODE", env_value)
    _get_hf_tokenizer("some-org/some-model")
    mock_auto.from_pretrained.assert_called_once_with(
        "some-org/some-model",
    )


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("thinkingmachines/Inkling", True),
        ("thinkingmachines/Inkling-2-Small", True),
        ("thinkingmachines/Inkling-2-Mini", True),
        ("thinkingmachines/Inkling-2-Mini-Base:peft:262144", True),
        ("moonshotai/Kimi-K3.1-Pro:peft:262144", True),
        ("moonshotai/Kimi-K2.6", False),
        ("Qwen/Qwen4-35B-A3B:peft:262144", True),
        ("Qwen/Qwen3.6-35B-A3B", False),
    ],
)
def test_is_tml_renderers_model(model_name: str, expected: bool) -> None:
    assert model_info.is_tml_renderers_model(model_name) is expected


@pytest.mark.parametrize(
    ("model_name", "tokenizer_class"),
    [
        ("thinkingmachines/Inkling", tokenizers.O200kBaseChatTokenizer),
        ("thinkingmachines/Inkling-2-Small:peft:262144", tokenizers.H200kBaseChatTokenizer),
        ("thinkingmachines/Inkling-2-Mini", tokenizers.H200kBaseChatTokenizer),
        ("moonshotai/Kimi-K3.1-Pro", tokenizers.KimiK3Tokenizer),
        ("Qwen/Qwen4-35B-A3B", tokenizers.Qwen4Tokenizer),
    ],
)
def test_tml_renderers_models_use_their_renderer_tokenizer(
    model_name: str, tokenizer_class: type
) -> None:
    tokenizer = tokenizer_utils.get_tokenizer(model_name)

    assert isinstance(tokenizer, tokenizer_utils.TmlRenderersTokenizerAdapter)
    assert type(tokenizer.tml_tokenizer) is tokenizer_class
    assert tokenizer.decode(tokenizer.encode("Hello world")) == "Hello world"


def test_encode_without_special_tokens_uses_native_surface() -> None:
    class NativeTokenizer:
        def encode_ordinary(self, text: str) -> list[int]:
            assert text == "hello"
            return [1, 2, 3]

    assert tokenizer_utils.encode_without_special_tokens(NativeTokenizer(), "hello") == [1, 2, 3]


def test_encode_without_special_tokens_disables_hf_specials() -> None:
    tokenizer = MagicMock()
    del tokenizer.encode_ordinary
    tokenizer.encode.return_value = [1, 2, 3]

    assert tokenizer_utils.encode_without_special_tokens(tokenizer, "hello") == [1, 2, 3]
    tokenizer.encode.assert_called_once_with("hello", add_special_tokens=False)


@patch("transformers.models.auto.tokenization_auto.AutoTokenizer")
def test_nemotron_3_5_super_tokenizer_skips_remote_code(
    mock_auto: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only its config.json is remote code; an explicit False avoids the interactive prompt."""
    monkeypatch.delenv("HF_TRUST_REMOTE_CODE", raising=False)
    _get_hf_tokenizer("nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16")
    mock_auto.from_pretrained.assert_called_once_with(
        "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16", trust_remote_code=False
    )
