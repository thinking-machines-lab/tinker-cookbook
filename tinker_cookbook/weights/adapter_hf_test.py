"""Offline native PEFT export tests for fused Qwen3.5 MoE checkpoints."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from tinker_cookbook.exceptions import WeightsAdapterError
from tinker_cookbook.weights import build_lora_adapter
from tinker_cookbook.weights._merge import apply_merge_op, detect_merge_profile, plan_merge_ops


@pytest.fixture
def moe_model_and_adapter(tmp_path: Path):
    # PEFT is optional for serving-only workflows, and no pretrained model is downloaded.
    pytest.importorskip("peft", minversion="0.22.0")
    from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    torch.manual_seed(0)
    config = Qwen3_5MoeConfig(
        text_config={
            "num_hidden_layers": 1,
            "layer_types": ["linear_attention"],
            "vocab_size": 64,
            "hidden_size": 32,
            "head_dim": 16,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 24,
            "shared_expert_intermediate_size": 32,
        },
        vision_config={
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
        },
    )
    model = Qwen3_5MoeForConditionalGeneration(config)
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir)
    model.name_or_path = str(model_dir)
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    prefix = "base_model.model.model.layers.0"
    r = 2
    weights = {}
    for name, a_shape, b_shape in (
        ("linear_attn.in_proj_q", (r, 32), (16, r)),
        ("linear_attn.in_proj_k", (r, 32), (16, r)),
        ("linear_attn.in_proj_v", (r, 32), (32, r)),
        # An ordinary module and split modules coexist in the same adapter.
        ("linear_attn.in_proj_z", (r, 32), (32, r)),
        ("mlp.experts.w1", (1, r, 32), (2, 24, r)),
        ("mlp.experts.w3", (2, r, 32), (2, 24, r)),
        ("mlp.experts.w2", (2, r, 24), (1, 32, r)),
    ):
        weights[f"{prefix}.{name}.lora_A.weight"] = torch.randn(a_shape)
        weights[f"{prefix}.{name}.lora_B.weight"] = torch.randn(b_shape)
    adapter_config = {"r": r, "lora_alpha": 3}
    save_file(weights, adapter_dir / "adapter_model.safetensors")
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_config))
    return model, model_dir, adapter_dir, weights, adapter_config


def test_native_peft_export_matches_keys_and_merge_delta(moe_model_and_adapter, tmp_path):
    from peft import PeftModel, get_peft_model_state_dict

    model, model_dir, adapter_dir, weights, adapter_config = moe_model_and_adapter
    state = model.state_dict()
    config = json.loads((model_dir / "config.json").read_text())
    profile = detect_merge_profile(config, set(state))
    ops = plan_merge_ops(weights, adapter_config, set(state), profile)
    expected = {key: state[key].clone() for key in ops}
    for components in ops.values():
        for component in components:
            apply_merge_op(expected, component)
    inputs = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        baseline = model.eval()(input_ids=inputs, use_cache=False).logits

    # Only the runtime model config is needed for native conversion.
    for shard in model_dir.glob("*.safetensors"):
        shard.unlink()
    output = tmp_path / "native"
    build_lora_adapter(
        base_model=str(model_dir),
        adapter_path=str(adapter_dir),
        output_path=str(output),
        target_format="hf_peft",
    )
    exported = load_file(output / "adapter_model.safetensors")
    native = PeftModel.from_pretrained(model, output, strict_adapter_check="error")
    loaded = get_peft_model_state_dict(native)
    assert exported.keys() == loaded.keys()
    assert len(loaded) == 8
    for key in exported:
        torch.testing.assert_close(exported[key], loaded[key])
    # In particular, a successful load must preserve each fused projection's
    # effective delta, not just matching tensor shapes and names.
    with torch.no_grad():
        adapted = native.eval()(input_ids=inputs, use_cache=False).logits
    merged_model = native.merge_and_unload().eval()
    merged = merged_model.state_dict()
    for key, tensor in expected.items():
        torch.testing.assert_close(merged[key], tensor, atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        merged_output = merged_model(input_ids=inputs, use_cache=False).logits
    assert (adapted - baseline).abs().max() > 1e-3
    torch.testing.assert_close(adapted, merged_output, atol=1e-4, rtol=1e-4)


def test_serving_export_has_different_target_keys(moe_model_and_adapter, tmp_path):
    from peft import PeftModel, get_peft_model_state_dict

    model, model_dir, adapter_dir, _, _ = moe_model_and_adapter
    output = tmp_path / "serving"
    build_lora_adapter(
        base_model=str(model_dir), adapter_path=str(adapter_dir), output_path=str(output)
    )
    exported = load_file(output / "adapter_model.safetensors")
    assert len(exported) == 20
    assert any("in_proj_q.lora_A" in key for key in exported)
    assert any("experts.0.gate_proj.lora_A" in key for key in exported)
    with pytest.warns(UserWarning, match="unexpected adapter keys"):
        native = PeftModel.from_pretrained(model, output)
    actual = get_peft_model_state_dict(native)
    assert actual.keys() != exported.keys()
    # Only the conventional in_proj_z pair can match this synthetic fixture.
    assert len(actual.keys() & exported.keys()) == 2


def test_native_export_rejects_unpaired_weight(moe_model_and_adapter, tmp_path):
    _, model_dir, adapter_dir, weights, _ = moe_model_and_adapter
    del weights[next(key for key in weights if key.endswith(".lora_A.weight"))]
    save_file(weights, adapter_dir / "adapter_model.safetensors")
    output = tmp_path / "broken"
    with pytest.raises(WeightsAdapterError, match="complete LoRA A/B tensor pairs"):
        build_lora_adapter(
            base_model=str(model_dir),
            adapter_path=str(adapter_dir),
            output_path=str(output),
            target_format="hf_peft",
        )
    assert not output.exists()


@pytest.mark.parametrize("head_name", ["lm_head", "unembed_tokens"])
def test_native_export_unembedding_aliases(moe_model_and_adapter, tmp_path, head_name):
    from peft import PeftModel, get_peft_model_state_dict

    model, model_dir, adapter_dir, _, config = moe_model_and_adapter
    rank = config["r"]
    a = torch.randn(rank, model.lm_head.in_features)
    b = torch.randn(model.lm_head.out_features, rank)
    prefix = f"base_model.model.model.{head_name}"
    save_file(
        {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b},
        adapter_dir / "adapter_model.safetensors",
    )
    expected = model.lm_head.weight.detach() + (b @ a) * (config["lora_alpha"] / rank)
    output = tmp_path / "native-head"
    build_lora_adapter(
        base_model=str(model_dir),
        adapter_path=str(adapter_dir),
        output_path=str(output),
        target_format="hf_peft",
    )
    exported = load_file(output / "adapter_model.safetensors")
    native = PeftModel.from_pretrained(model, output, strict_adapter_check="error")
    assert exported.keys() == get_peft_model_state_dict(native, save_embedding_layers=False).keys()
    assert len(exported) == 2
    torch.testing.assert_close(native.merge_and_unload().lm_head.weight, expected)


def test_native_export_rejects_misaligned_split_qkv(moe_model_and_adapter, tmp_path):
    _, model_dir, adapter_dir, weights, config = moe_model_and_adapter
    prefix = "base_model.model.model.layers.0.linear_attn"
    # The total QKV dimension remains 64, but Q and K would land in
    # the wrong subprojections if offsets were inferred from these factors.
    weights[f"{prefix}.in_proj_q.lora_B.weight"] = torch.randn(8, config["r"])
    weights[f"{prefix}.in_proj_k.lora_B.weight"] = torch.randn(24, config["r"])
    save_file(weights, adapter_dir / "adapter_model.safetensors")
    output = tmp_path / "broken-qkv"
    with pytest.raises(WeightsAdapterError, match="Invalid split QKV output dimension"):
        build_lora_adapter(
            base_model=str(model_dir),
            adapter_path=str(adapter_dir),
            output_path=str(output),
            target_format="hf_peft",
        )
    assert not output.exists()
