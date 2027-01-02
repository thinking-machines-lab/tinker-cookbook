"""Unit and equivalence tests for FP8 blockwise quantization and fused 3D expert export."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tinker_cookbook.weights._export._quantized import (
    _FP8_BLOCK_SIZE,
    _FP8_MAX,
    FP8BlockFormat,
    dequantize_blockwise,
    quantize_blockwise,
)


def _reference_quantize_blockwise(
    tensor: torch.Tensor,
    block_size: tuple[int, int] = (_FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference float32 blockwise FP8 quantization using explicit block iteration."""
    rows, cols = tensor.shape
    rb, cb = block_size
    pad_rows = (rb - rows % rb) % rb
    pad_cols = (cb - cols % cb) % cb
    if pad_rows > 0 or pad_cols > 0:
        padded = torch.zeros(rows + pad_rows, cols + pad_cols, dtype=torch.float32)
        padded[:rows, :cols] = tensor.float()
    else:
        padded = tensor.float()

    pr, pc = padded.shape
    nr, nc = pr // rb, pc // cb
    blocks = padded.reshape(nr, rb, nc, cb).permute(0, 2, 1, 3)
    block_max = blocks.abs().reshape(nr, nc, -1).max(dim=-1).values.clamp(min=1e-12)
    scale_inv = (block_max / _FP8_MAX).float()
    inv_scale = 1.0 / scale_inv.unsqueeze(-1).unsqueeze(-1)
    clamped = (blocks * inv_scale).clamp(-_FP8_MAX, _FP8_MAX)
    quantized = clamped.permute(0, 2, 1, 3).reshape(pr, pc)[:rows, :cols].to(torch.float8_e4m3fn)
    return quantized, scale_inv


def _reference_dequantize_blockwise(
    quantized: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (_FP8_BLOCK_SIZE, _FP8_BLOCK_SIZE),
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    rows, cols = quantized.shape
    rb, cb = block_size
    pad_rows = (rb - rows % rb) % rb
    pad_cols = (cb - cols % cb) % cb
    padded = torch.zeros(rows + pad_rows, cols + pad_cols, dtype=torch.float32)
    padded[:rows, :cols] = quantized.float()
    pr, pc = padded.shape
    blocks = padded.reshape(pr // rb, rb, pc // cb, cb).permute(0, 2, 1, 3)
    result = (blocks * scale_inv.unsqueeze(-1).unsqueeze(-1)).permute(0, 2, 1, 3).reshape(pr, pc)
    return result[:rows, :cols].to(dtype)


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((128, 128), (128, 128)),
        ((256, 384), (128, 128)),
        ((1, 1), (1, 1)),
        ((5, 7), (2, 3)),
        ((129, 257), (64, 64)),
        ((300, 513), (128, 128)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_quantize_blockwise_matches_float32_reference(
    shape: tuple[int, int],
    block_size: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    tensor = torch.randn(shape, dtype=dtype)

    actual_q, actual_s = quantize_blockwise(tensor, block_size=block_size)
    expected_q, expected_s = _reference_quantize_blockwise(tensor, block_size=block_size)

    assert actual_q.dtype == torch.float8_e4m3fn
    assert actual_s.dtype == torch.float32
    assert actual_q.shape == shape
    assert torch.equal(actual_q.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(actual_s, expected_s)


def test_quantize_blockwise_edge_values_and_non_contiguous() -> None:
    torch.manual_seed(7)
    # All zeros
    zeros = torch.zeros((260, 260), dtype=torch.bfloat16)
    qz, sz = quantize_blockwise(zeros, block_size=(128, 128))
    ref_qz, ref_sz = _reference_quantize_blockwise(zeros, block_size=(128, 128))
    assert torch.equal(qz.view(torch.uint8), ref_qz.view(torch.uint8))
    assert torch.equal(sz, ref_sz)

    # All negative values
    neg = -torch.abs(torch.randn((260, 130), dtype=torch.float32)) - 0.25
    qn, sn = quantize_blockwise(neg, block_size=(128, 128))
    ref_qn, ref_sn = _reference_quantize_blockwise(neg, block_size=(128, 128))
    assert torch.equal(qn.view(torch.uint8), ref_qn.view(torch.uint8))
    assert torch.equal(sn, ref_sn)

    # Non-contiguous transposed input
    non_contig = torch.randn((384, 256), dtype=torch.bfloat16).t()
    assert not non_contig.is_contiguous()
    qt, st = quantize_blockwise(non_contig, block_size=(128, 128))
    ref_qt, ref_st = _reference_quantize_blockwise(non_contig, block_size=(128, 128))
    assert torch.equal(qt.view(torch.uint8), ref_qt.view(torch.uint8))
    assert torch.equal(st, ref_st)

    # Does not mutate caller's float32 tensor (aligned or padded)
    for shape in ((256, 256), (260, 260)):
        original = torch.randn(shape, dtype=torch.float32)
        snapshot = original.clone()
        quantize_blockwise(original, block_size=(128, 128))
        assert torch.equal(original, snapshot)


@pytest.mark.parametrize(
    ("shape", "block_size"),
    [
        ((128, 128), (128, 128)),
        ((5, 7), (2, 3)),
        ((300, 513), (128, 128)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_dequantize_blockwise_matches_reference(
    shape: tuple[int, int],
    block_size: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(99)
    tensor = torch.randn(shape, dtype=torch.bfloat16)
    q, s = quantize_blockwise(tensor, block_size=block_size)

    actual = dequantize_blockwise(q, s, block_size=block_size, dtype=dtype)
    expected = _reference_dequantize_blockwise(q, s, block_size=block_size, dtype=dtype)

    assert actual.dtype == dtype
    assert actual.shape == shape
    assert torch.equal(actual, expected)


def test_quantize_blockwise_rejects_non_2d() -> None:
    t3 = torch.zeros((2, 128, 128), dtype=torch.bfloat16)
    with pytest.raises(AssertionError, match="Expected 2D tensor"):
        quantize_blockwise(t3)
    with pytest.raises(AssertionError, match="Expected 2D tensor"):
        dequantize_blockwise(t3, torch.ones((2, 1, 1)))


def test_fused_3d_experts_aligned_padded_and_empty(tmp_path: Path) -> None:
    fmt = FP8BlockFormat({}, tmp_path, serving_format="compressed", device="cpu")
    torch.manual_seed(123)

    # Small aligned (single-pass path)
    small = torch.randn((4, 256, 384), dtype=torch.bfloat16)
    res_small = fmt.post_merge_transform("model.layers.0.mlp.experts.gate_up_proj", small)
    scale_key = "model.layers.0.mlp.experts.gate_up_proj.weight_scale"
    for idx in range(small.shape[0]):
        exp_q, exp_s = _reference_quantize_blockwise(small[idx])
        assert torch.equal(res_small[scale_key][idx], exp_s)
        assert torch.equal(
            res_small["model.layers.0.mlp.experts.gate_up_proj"][idx].view(torch.uint8),
            exp_q.view(torch.uint8),
        )

    # Padded 3D tensor
    padded = torch.randn((6, 260, 390), dtype=torch.float32)
    res_pad = fmt.post_merge_transform("model.layers.0.mlp.experts.down_proj", padded)
    pad_scale_key = "model.layers.0.mlp.experts.down_proj.weight_scale"
    for idx in range(padded.shape[0]):
        exp_q, exp_s = _reference_quantize_blockwise(padded[idx])
        assert torch.equal(res_pad[pad_scale_key][idx], exp_s)
        assert torch.equal(
            res_pad["model.layers.0.mlp.experts.down_proj"][idx].view(torch.uint8),
            exp_q.view(torch.uint8),
        )

    # Large 3D tensor (> 64 MiB float32 working set -> exercises chunked expert path)
    large = torch.randn((24, 1024, 1024), dtype=torch.bfloat16)
    res_large = fmt.post_merge_transform("model.layers.1.mlp.experts.gate_up_proj", large)
    large_scale_key = "model.layers.1.mlp.experts.gate_up_proj.weight_scale"
    assert res_large["model.layers.1.mlp.experts.gate_up_proj"].shape == large.shape
    assert res_large[large_scale_key].shape == (24, 8, 8)
    for idx in (0, 7, 15, 23):
        exp_q, exp_s = _reference_quantize_blockwise(large[idx])
        assert torch.equal(res_large[large_scale_key][idx], exp_s)
        assert torch.equal(
            res_large["model.layers.1.mlp.experts.gate_up_proj"][idx].view(torch.uint8),
            exp_q.view(torch.uint8),
        )

    # Empty 0-expert tensor
    empty = torch.empty((0, 256, 256), dtype=torch.bfloat16)
    res_empty = fmt.post_merge_transform("model.layers.0.mlp.experts.gate_up_proj", empty)
    assert res_empty["model.layers.0.mlp.experts.gate_up_proj"].shape == (0, 256, 256)
    assert res_empty[scale_key].shape == (0, 2, 2)
