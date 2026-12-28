"""Full-model export strategy.

Loads the entire base model into memory, merges LoRA adapter weights in-place,
and saves via ``model.save_pretrained()``. This is the original merge behavior
and serves as the fallback when shard-by-shard processing isn't suitable.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)

from tinker_cookbook.exceptions import WeightsMergeError
from tinker_cookbook.weights._artifacts import load_adapter_weights
from tinker_cookbook.weights._export import (
    cleanup_on_failure,
    is_multimodal,
    is_multimodal_from_dict,
    save_tokenizer_and_processor,
)
from tinker_cookbook.weights._merge import has_tied_embeddings, merge_adapter_weights

logger = logging.getLogger(__name__)


def build_full(
    *,
    base_model: str,
    adapter_path: str,
    output_path: str,
    dtype: str,
    torch_dtype: torch.dtype,
    trust_remote_code: bool,
    config_dict: dict,
) -> None:
    """Merge by loading the entire base model into memory.

    Args:
        base_model: HuggingFace model name or local path.
        adapter_path: Path to adapter directory.
        output_path: Where to write the merged model.
        dtype: String dtype name (for logging).
        torch_dtype: Torch dtype for model loading.
        trust_remote_code: Whether to trust remote code for HF loading.
        config_dict: Parsed config.json dict (loaded by dispatcher).
    """
    # Fail fast if output already exists (before any expensive work)
    out = Path(output_path)
    if out.exists():
        raise FileExistsError(f"Output path already exists: {out}")

    # Validate adapter exists before loading the (potentially huge) base model
    adapter_weights, adapter_config = load_adapter_weights(Path(adapter_path))

    out.mkdir(parents=True, exist_ok=False)

    try:
        logger.info("Loading base model: %s (dtype=%s)", base_model, dtype)
        config = AutoConfig.from_pretrained(base_model, trust_remote_code=trust_remote_code)
        # Load the aliases independently. Transformers 4 can discard a head-only checkpoint.
        output_update = any(
            name.endswith((".unembed_tokens.lora_A.weight", ".lm_head.lora_A.weight"))
            for name in adapter_weights
        )
        if output_update:
            config.tie_word_embeddings = config.get_text_config().tie_word_embeddings = False
        auto_cls = AutoModelForImageTextToText if is_multimodal(config) else AutoModelForCausalLM
        loaded = auto_cls.from_pretrained(
            base_model,
            config=config,
            dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            output_loading_info=True,
        )
        assert isinstance(loaded, tuple)  # output_loading_info=True
        hf_model, info = loaded
        if output_update:
            missing = info["missing_keys"]
            missing_input = any(name.endswith("embed_tokens.weight") for name in missing)
            tied = has_tied_embeddings(config_dict)
            if "lm_head.weight" in missing:
                if not tied or missing_input:
                    raise WeightsMergeError("Missing lm_head.weight in base checkpoint")
                hf_model.get_submodule("lm_head").weight = hf_model.get_input_embeddings().weight
            elif tied and missing_input:
                hf_model.get_input_embeddings().weight = hf_model.get_parameter("lm_head.weight")

        logger.info("Merging adapter weights")
        merge_adapter_weights(hf_model, adapter_weights, adapter_config)

        logger.info("Saving merged model to: %s", out)
        hf_model.save_pretrained(out)

        save_tokenizer_and_processor(base_model, out, is_multimodal_from_dict(config_dict))

        logger.info("Done — merged model saved to %s", out)
    except Exception:
        cleanup_on_failure(out)
        raise
