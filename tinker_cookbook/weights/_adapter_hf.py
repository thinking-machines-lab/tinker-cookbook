"""Native Transformers/PEFT adapter export for fused Qwen3.5 MoE weights."""

from __future__ import annotations

import torch

from tinker_cookbook.exceptions import WeightsAdapterError, WeightsMergeError
from tinker_cookbook.weights._merge import MergeOp, detect_merge_profile, plan_merge_ops


def _pack_factors(
    ops: list[MergeOp], target_shape: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Keep each row slice's low-rank delta independent via a block-diagonal B."""
    rank = sum(op.lora_A.shape[-2] for op in ops)
    out_features, in_features = target_shape[-2:]
    a_parts = []
    b = ops[0].lora_B.new_zeros((*target_shape[:-2], out_features, rank))
    rank_start = 0
    for op in ops:
        a = op.lora_A
        b_part = op.lora_B
        part_rank = a.shape[-2]
        if (
            a.shape[:-2] != target_shape[:-2]
            or b_part.shape[:-2] != target_shape[:-2]
            or a.shape[-1] != in_features
            or b_part.shape[-1] != part_rank
            or op.fused_proj_interleaved
        ):
            raise WeightsAdapterError(f"Incompatible LoRA factor shapes for {op.target_key!r}.")

        if op.fused_proj_idx is not None:
            part_rows = out_features // 2
            row_start = op.fused_proj_idx * part_rows
            if b_part.shape[-2] != part_rows or out_features % 2:
                raise WeightsAdapterError(f"Invalid fused expert projection for {op.target_key!r}.")
        else:
            row_start = op.slice_start or 0
            part_rows = b_part.shape[-2]
            if op.slice_start is None and part_rows != out_features:
                raise WeightsAdapterError(f"Invalid LoRA output dimension for {op.target_key!r}.")
        if row_start < 0 or row_start + part_rows > out_features:
            raise WeightsAdapterError(
                f"LoRA projection exceeds target shape for {op.target_key!r}."
            )
        a_parts.append(a)
        b[..., row_start : row_start + part_rows, rank_start : rank_start + part_rank] = b_part
        rank_start += part_rank

    a = torch.cat(a_parts, dim=-2)
    if len(target_shape) == 3:
        # PEFT ParamWrapper stores A as (expert, rank, in) and B as
        # (out, rank, expert) before flattening the expert/rank axes.
        a = a.reshape(-1, in_features)
        b = b.permute(1, 2, 0).reshape(out_features, -1)
    return a.contiguous(), b.contiguous(), rank


def convert_qwen35_hf_adapter(
    adapter_weights: dict[str, torch.Tensor],
    adapter_config: dict,
    base_model: str,
    model_config: dict,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Plan LoRA factors and use a meta-device PEFT model to resolve exact output keys.

    No base model tensors are loaded. A weight-free model skeleton gives
    the runtime layout, including any checkpoint-to-model weight conversion.
    """
    if (
        model_config.get("model_type") != "qwen3_5_moe"
        or model_config.get("architectures") != ["Qwen3_5MoeForConditionalGeneration"]
        or model_config.get("quantization_config")
    ):
        raise WeightsAdapterError(
            "target_format='hf_peft' currently supports only unquantized "
            "Qwen3_5MoeForConditionalGeneration checkpoints with fused expert parameters."
        )

    try:
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from peft.tuners.lora.layer import LoraLayer, ParamWrapper
        from transformers import (
            Qwen3_5MoeConfig,
            Qwen3_5MoeForConditionalGeneration,
            Qwen3_5MoeTextConfig,
        )
    except ImportError as exc:
        raise WeightsAdapterError(
            "target_format='hf_peft' requires the 'hf-peft' extra "
            "(PEFT and Transformers with Qwen3.5 MoE support)."
        ) from exc

    # Ignore no arbitrary checkpoint tensors in native mode.
    a_suffix, b_suffix = ".lora_A.weight", ".lora_B.weight"
    modules_a = {key.removesuffix(a_suffix) for key in adapter_weights if key.endswith(a_suffix)}
    modules_b = {key.removesuffix(b_suffix) for key in adapter_weights if key.endswith(b_suffix)}
    if (
        not modules_a
        or modules_a != modules_b
        or len(adapter_weights) != len(modules_a) + len(modules_b)
    ):
        raise WeightsAdapterError("Native PEFT conversion requires complete LoRA A/B tensor pairs.")

    config = Qwen3_5MoeConfig.from_dict(model_config)
    text_config = config.text_config
    if not isinstance(text_config, Qwen3_5MoeTextConfig):
        raise WeightsAdapterError("Invalid Qwen3.5 MoE text configuration.")
    key_rows = text_config.linear_num_key_heads * text_config.linear_key_head_dim
    value_rows = text_config.linear_num_value_heads * text_config.linear_value_head_dim
    split_rows = {"in_proj_q": key_rows, "in_proj_k": key_rows, "in_proj_v": value_rows}
    # The merge planner infers split offsets from adapter factors. Validate
    # their widths against the actual architecture before planning so that
    # a malformed Q/K partition cannot pass merely because the total fits.
    for module in modules_b:
        expected_rows = split_rows.get(module.rsplit(".", 1)[-1])
        if expected_rows is not None:
            factor = adapter_weights[module + b_suffix]
            if factor.ndim != 2 or factor.shape[0] != expected_rows:
                raise WeightsAdapterError(
                    f"Invalid split QKV output dimension for {module!r}: "
                    f"expected {expected_rows} rows, got shape {tuple(factor.shape)}."
                )

    with torch.device("meta"):
        model = Qwen3_5MoeForConditionalGeneration(config)
    model.name_or_path = base_model
    model_state_shapes = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    profile = detect_merge_profile(model_config, set(model_state_shapes))
    if profile.expert_layout != "fused_concatenated":
        raise WeightsAdapterError("Native PEFT conversion requires fused expert parameters.")

    # Tinker checkpoints can also spell the unembedding target "lm_head".
    # Normalize the alias to the name understood by the Qwen merge planner.
    source_head = "base_model.model.model.lm_head."
    canonical_head = "base_model.model.model.unembed_tokens."
    planning_weights = {
        canonical_head + key.removeprefix(source_head)
        if key.startswith(source_head)
        else key: value
        for key, value in adapter_weights.items()
    }
    if len(planning_weights) != len(adapter_weights):
        raise WeightsAdapterError("Adapter contains conflicting unembedding target aliases.")

    try:
        # Reuse the merge planner's model-specific remaps, QKV slices and
        # expert broadcast logic. It folds alpha/r into B, so use scaling 1
        # in the generated PEFT config, including for expanded fused ranks.
        ops = plan_merge_ops(planning_weights, adapter_config, set(model_state_shapes), profile)
    except (KeyError, ValueError, WeightsMergeError) as exc:
        raise WeightsAdapterError(f"Cannot plan native PEFT adapter: {exc}") from exc
    if sum(len(components) for components in ops.values()) != len(modules_a):
        raise WeightsAdapterError("Native PEFT conversion did not account for every LoRA pair.")

    packed = {
        key: _pack_factors(components, model_state_shapes[key]) for key, components in ops.items()
    }
    if not packed:
        raise WeightsAdapterError("No target weights found for native PEFT conversion.")

    target_modules = sorted(
        key.removesuffix(".weight") for key in packed if key.endswith(".weight")
    )
    target_parameters = sorted(key for key in packed if not key.endswith(".weight"))
    rank_pattern = {key.removesuffix(".weight"): factors[2] for key, factors in packed.items()}
    base_rank = adapter_config["r"]
    peft_config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": base_rank,
        "lora_alpha": base_rank,
        "target_modules": target_modules,
        "target_parameters": target_parameters,
        "rank_pattern": rank_pattern,
        "alpha_pattern": rank_pattern,
        "inference_mode": True,
        "lora_dropout": 0.0,
        "bias": "none",
    }

    with torch.device("meta"):
        peft_model = get_peft_model(model, LoraConfig(**peft_config), low_cpu_mem_usage=True)

    # The exporter has only LoRA factors, including when lm_head is targeted.
    expected = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
    weights: dict[str, torch.Tensor] = {}
    matched_targets: set[str] = set()
    for name, module in peft_model.named_modules():
        if not isinstance(module, LoraLayer) or not name.startswith("base_model.model."):
            continue
        target = name.removeprefix("base_model.model.")
        if isinstance(module, ParamWrapper):
            target = target.replace(".base_layer", "") + "." + module.parameter_name
        else:
            target += ".weight"
        if target not in packed or target in matched_targets:
            raise WeightsAdapterError(f"Unexpected PEFT target: {target!r}.")
        matched_targets.add(target)
        a, b, _ = packed[target]
        weights[f"{name}.lora_A.weight"] = a
        weights[f"{name}.lora_B.weight"] = b

    if matched_targets != packed.keys() or weights.keys() != expected.keys():
        raise WeightsAdapterError("Generated adapter keys do not match the native PEFT model.")
    for key, tensor in weights.items():
        if tensor.shape != expected[key].shape:
            raise WeightsAdapterError(
                f"Native adapter tensor {key!r} has shape {tensor.shape}; expected {expected[key].shape}."
            )
    return weights, peft_config
