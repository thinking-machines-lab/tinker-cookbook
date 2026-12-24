"""Unit tests for MXFP4 quantization math."""

import warnings

import numpy as np
import pytest
import torch

from tinker_cookbook.weights._mxfp4 import (
    _FP4_E2M1_VALUES,
    dequantize_mxfp4,
    pack_mxfp4,
    quantize_mxfp4,
    unpack_mxfp4,
)


def _reference_pack_argmin(values: torch.Tensor) -> torch.Tensor:
    """Reference brute-force nearest-neighbor pack using |v - lut| argmin."""
    lut = torch.tensor(_FP4_E2M1_VALUES, dtype=torch.float32, device=values.device)
    diffs = (values.unsqueeze(-1) - lut.unsqueeze(0)).abs()
    indices = diffs.argmin(dim=-1).to(torch.uint8)
    pairs = indices.reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4)


class TestUnpackPack:
    def test_roundtrip_all_fp4_values(self):
        """All 16 FP4 E2M1 values survive pack/unpack."""
        # Create a block with all 16 possible nibble values (0-15)
        # packed as pairs: (0,1), (2,3), ..., (14,15)
        packed = torch.zeros(8, dtype=torch.uint8)
        for i in range(8):
            low = i * 2
            high = i * 2 + 1
            packed[i] = low | (high << 4)

        unpacked = unpack_mxfp4(packed.unsqueeze(0))  # (1, 16)
        repacked = pack_mxfp4(unpacked)  # (1, 8)
        reunpacked = unpack_mxfp4(repacked)

        assert torch.equal(unpacked, reunpacked)

    def test_unpack_known_values(self):
        """Verify unpack produces correct FP4 float values."""
        # Pack: low=2 (FP4=1.0), high=5 (FP4=3.0)
        packed = torch.tensor([2 | (5 << 4)], dtype=torch.uint8)
        unpacked = unpack_mxfp4(packed.unsqueeze(0))
        assert unpacked[0, 0].item() == pytest.approx(1.0)
        assert unpacked[0, 1].item() == pytest.approx(3.0)

    def test_unpack_negative_values(self):
        """Verify negative FP4 values."""
        # Pack: low=10 (FP4=-1.0), high=13 (FP4=-3.0)
        packed = torch.tensor([10 | (13 << 4)], dtype=torch.uint8)
        unpacked = unpack_mxfp4(packed.unsqueeze(0))
        assert unpacked[0, 0].item() == pytest.approx(-1.0)
        assert unpacked[0, 1].item() == pytest.approx(-3.0)

    def test_pack_snaps_to_nearest(self):
        """Values between FP4 representable points snap to nearest."""
        # 0.7 is between 0.5 and 1.0, should snap to 0.5 (closer)
        # 1.3 is between 1.0 and 1.5, should snap to 1.5 (closer)
        values = torch.tensor([[0.7, 1.3]], dtype=torch.float32)
        packed = pack_mxfp4(values)
        unpacked = unpack_mxfp4(packed)
        assert unpacked[0, 0].item() == pytest.approx(0.5)
        assert unpacked[0, 1].item() == pytest.approx(1.5)


class TestE8M0Scales:
    def test_scale_encoding(self):
        """E8M0 scale: uint8=127 -> 2^0 = 1.0."""
        blocks = torch.zeros(1, 1, 1, 16, dtype=torch.uint8)
        scales = torch.tensor([[[127]]], dtype=torch.uint8)
        result = dequantize_mxfp4(blocks, scales, (1, 1, 32))
        # All zeros * scale 1.0 = all zeros
        assert (result == 0).all()

    def test_scale_power_of_two(self):
        """E8M0 scale: uint8=130 -> 2^3 = 8.0."""
        # Put FP4 value 1.0 (nibble=2) in low position
        blocks = torch.tensor([[[[2 | (0 << 4)] + [0] * 15]]], dtype=torch.uint8)
        scales = torch.tensor([[[130]]], dtype=torch.uint8)  # 2^(130-127) = 8.0
        result = dequantize_mxfp4(blocks, scales, (1, 1, 32))
        # FP4(1.0) * 8.0 = 8.0
        assert result[0, 0, 0].item() == pytest.approx(8.0, abs=0.1)


class TestQuantizeDequantize:
    def test_roundtrip_small_tensor(self):
        """Quantize -> dequantize produces values close to original."""
        torch.manual_seed(42)
        tensor = torch.randn(2, 4, 64, dtype=torch.bfloat16) * 0.1
        blocks, scales = quantize_mxfp4(tensor)
        recovered = dequantize_mxfp4(blocks, scales, tensor.shape)
        # FP4 has very low precision, but relative error should be bounded
        rel_error = (recovered.float() - tensor.float()).abs() / (tensor.float().abs() + 1e-6)
        assert rel_error.mean() < 1.0, f"Mean relative error too high: {rel_error.mean()}"

    def test_roundtrip_preserves_shape(self):
        """Output shape matches input shape."""
        tensor = torch.randn(4, 128, 64, dtype=torch.bfloat16) * 0.01
        blocks, scales = quantize_mxfp4(tensor)
        recovered = dequantize_mxfp4(blocks, scales, tensor.shape)
        assert recovered.shape == tensor.shape

    def test_blocks_dtype_uint8(self):
        tensor = torch.randn(2, 4, 32, dtype=torch.bfloat16)
        blocks, scales = quantize_mxfp4(tensor)
        assert blocks.dtype == torch.uint8
        assert scales.dtype == torch.uint8

    def test_blocks_shape(self):
        """Blocks pack 2 values per byte: last dim = block_size // 2."""
        tensor = torch.randn(2, 4, 64, dtype=torch.bfloat16)
        blocks, scales = quantize_mxfp4(tensor)
        # 64 / 32 = 2 blocks, each packed to 16 bytes
        assert blocks.shape == (2, 4, 2, 16)
        assert scales.shape == (2, 4, 2)

    def test_in_dim_not_divisible_raises(self):
        tensor = torch.randn(2, 4, 33, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="divisible by block_size"):
            quantize_mxfp4(tensor)

    def test_zeros_roundtrip(self):
        tensor = torch.zeros(2, 4, 32, dtype=torch.bfloat16)
        blocks, scales = quantize_mxfp4(tensor)
        recovered = dequantize_mxfp4(blocks, scales, tensor.shape)
        assert (recovered == 0).all()

    def test_exact_fp4_values_roundtrip(self):
        """Values that are exactly representable in FP4 should round-trip exactly."""
        # FP4 representable: 0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6
        exact_vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0]
        # Pad to block_size=32
        padded = exact_vals + [0.0] * (32 - len(exact_vals))
        tensor = torch.tensor([[padded]], dtype=torch.bfloat16)
        blocks, scales = quantize_mxfp4(tensor)
        recovered = dequantize_mxfp4(blocks, scales, tensor.shape)
        for i, val in enumerate(exact_vals):
            assert recovered[0, 0, i].item() == pytest.approx(val, abs=0.01), (
                f"Value {val} at index {i} became {recovered[0, 0, i].item()}"
            )


class TestBitExactEquivalenceAndEdgeCases:
    def test_unpack_all_256_byte_values(self):
        """Byte-pair LUT unpack matches per-nibble lookup for every uint8 value 0..255."""
        all_bytes = torch.arange(256, dtype=torch.uint8)
        got = unpack_mxfp4(all_bytes)
        assert got.shape == (512,)
        assert got.dtype == torch.float32
        expected = torch.tensor(
            [
                val
                for b in range(256)
                for val in (_FP4_E2M1_VALUES[b & 0x0F], _FP4_E2M1_VALUES[(b >> 4) & 0x0F])
            ],
            dtype=torch.float32,
        )
        assert torch.equal(got, expected)

    @pytest.mark.parametrize(
        "dtype,np_dtype", [(torch.float32, np.float32), (torch.float64, np.float64)]
    )
    def test_pack_midpoints_and_ulp_neighbors_match_argmin(
        self, dtype: torch.dtype, np_dtype: type[np.floating]
    ):
        """Exact tie-breaking at all ±midpoints and ±1 ULP neighbors matches argmin."""
        levels_and_mids = [
            0.0,
            0.25,
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            5.0,
            6.0,
        ]
        pts: list[np.floating] = []
        for x in levels_and_mids:
            for sign in (1.0, -1.0):
                v = np_dtype(sign * x)
                pts.extend(
                    [v, np.nextafter(v, np_dtype(np.inf)), np.nextafter(v, np_dtype(-np.inf))]
                )
        if len(pts) % 2:
            pts.append(np_dtype(0.0))
        tensor = torch.from_numpy(np.array(pts, dtype=np_dtype))
        assert torch.equal(pack_mxfp4(tensor), _reference_pack_argmin(tensor))

    def test_pack_exhaustive_float16_and_bfloat16(self):
        """Matches argmin across all finite float16 values and all in-precision bfloat16 values."""
        u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)

        fp16_all = u16.view(torch.float16)
        finite_fp16 = fp16_all[torch.isfinite(fp16_all)]
        if len(finite_fp16) % 2:
            finite_fp16 = finite_fp16[:-1]
        assert torch.equal(pack_mxfp4(finite_fp16), _reference_pack_argmin(finite_fp16))

        # For |v| >= 2^27, float32 ULP >= 16 so brute-force |v - lut| ties all 16 entries to 0;
        # verify exact match with argmin for all finite bf16 below 2^25.
        bf16_all = u16.view(torch.bfloat16)
        safe_bf16 = bf16_all[torch.isfinite(bf16_all) & (bf16_all.abs() < 2**25)]
        if len(safe_bf16) % 2:
            safe_bf16 = safe_bf16[:-1]
        assert torch.equal(pack_mxfp4(safe_bf16), _reference_pack_argmin(safe_bf16))

    def test_pack_zeros_subnormals_and_saturation(self):
        """±0.0, subnormals, and ±0.25 map to nibble 0; out-of-range and ±inf saturate to ±6.0."""
        vals = torch.tensor(
            [0.0, -0.0, 1e-45, -1e-45, 0.25, -0.25, 100.0, -100.0, float("inf"), float("-inf")],
            dtype=torch.float32,
        )
        packed = pack_mxfp4(vals)
        # Expected nibbles: (0,0), (0,0), (0,0), (7,15), (7,15)
        expected = torch.tensor(
            [0x00, 0x00, 0x00, 7 | (15 << 4), 7 | (15 << 4)],
            dtype=torch.uint8,
        )
        assert torch.equal(packed, expected)

    def test_non_contiguous_inputs_exact_and_no_warnings(self):
        """Non-contiguous, sliced, and expanded inputs match contiguous results with zero warnings and no mutation."""
        torch.manual_seed(7)
        base_bf16 = (torch.randn(2, 64, 96, dtype=torch.bfloat16) * 0.2).transpose(-1, -2)
        base_bf16_before = base_bf16.clone()

        f32_contig = torch.randn(2, 96, 64, dtype=torch.float32) * 0.2
        f32_contig_before = f32_contig.clone()
        f32_transposed = f32_contig.transpose(-1, -2)

        f32_step_base = torch.randn(4, 32, dtype=torch.float32) * 0.2
        f32_step_before = f32_step_base.clone()
        f32_step = f32_step_base[::2]

        f32_narrow_base = torch.randn(4, 64, dtype=torch.float32) * 0.2
        f32_narrow_before = f32_narrow_base.clone()
        f32_narrow = f32_narrow_base[:, :32]

        f32_expand_base = torch.randn(1, 32, dtype=torch.float32) * 0.2
        f32_expand_before = f32_expand_base.clone()
        f32_expand = f32_expand_base.expand(4, 32)

        f32_views = [
            (f32_transposed, f32_contig, f32_contig_before),
            (f32_step, f32_step_base, f32_step_before),
            (f32_narrow, f32_narrow_base, f32_narrow_before),
            (f32_expand, f32_expand_base, f32_expand_before),
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            b_nc, s_nc = quantize_mxfp4(base_bf16)
            b_c, s_c = quantize_mxfp4(base_bf16.contiguous())
            p_nc = pack_mxfp4(f32_transposed)
            p_c = pack_mxfp4(f32_transposed.contiguous())
            _ = quantize_mxfp4(f32_contig)
            view_results = [
                (quantize_mxfp4(view), quantize_mxfp4(view.contiguous()), owner, before)
                for view, owner, before in f32_views
            ]

        assert torch.equal(b_nc, b_c)
        assert torch.equal(s_nc, s_c)
        assert torch.equal(p_nc, p_c)
        assert torch.equal(base_bf16, base_bf16_before)
        assert torch.equal(f32_contig, f32_contig_before)
        for (got_b, got_s), (exp_b, exp_s), owner, before in view_results:
            assert torch.equal(got_b, exp_b)
            assert torch.equal(got_s, exp_s)
            assert torch.equal(owner, before)

    def test_empty_and_multidimensional_shapes(self):
        """Empty tensors and 1D..4D shapes round-trip with expected output shapes."""
        empty_vals = torch.empty((0, 32), dtype=torch.float32)
        assert pack_mxfp4(empty_vals).shape == (0, 16)
        b_empty, s_empty = quantize_mxfp4(empty_vals)
        assert b_empty.shape == (0, 1, 16)
        assert s_empty.shape == (0, 1)
        assert unpack_mxfp4(b_empty).shape == (0, 1, 32)
        assert dequantize_mxfp4(b_empty, s_empty, (0, 32)).shape == (0, 32)

        torch.manual_seed(11)
        for shape in [(32,), (4, 64), (2, 3, 64), (2, 2, 4, 96)]:
            t = torch.randn(shape, dtype=torch.bfloat16) * 0.5
            blocks, scales = quantize_mxfp4(t)
            expected_blocks = (*shape[:-1], shape[-1] // 32, 16)
            expected_scales = (*shape[:-1], shape[-1] // 32)
            assert blocks.shape == expected_blocks
            assert scales.shape == expected_scales
            assert dequantize_mxfp4(blocks, scales, shape).shape == shape

    def test_quantize_matches_reference_on_diverse_blocks(self):
        """quantize_mxfp4 is bit-exact against reference on mixed-sign, all-negative, and zero blocks."""
        torch.manual_seed(99)
        blocks_in = torch.stack(
            [
                torch.randn(32),
                -torch.rand(32).clamp(min=0.01) * 5.0,  # all-negative block
                torch.zeros(32),  # all-zero block
                torch.full((32,), -0.0),  # negative-zero block
                torch.randn(32) * 1e-8,  # tiny-magnitude block
                torch.randn(32) * 1e4,  # large-magnitude block
            ]
        )
        got_blocks, got_scales = quantize_mxfp4(blocks_in)

        grouped = blocks_in.float().reshape(6, 1, 32)
        ref_max = grouped.abs().amax(dim=-1).clamp(min=1e-12)
        ref_exp = torch.ceil(torch.log2(ref_max / 6.0)).clamp(min=-127, max=127)
        ref_scales = (ref_exp + 127).to(torch.uint8)
        ref_norm = (grouped / torch.pow(2.0, ref_exp).unsqueeze(-1)).clamp(-6.0, 6.0)
        ref_blocks = _reference_pack_argmin(ref_norm)

        assert torch.equal(got_scales, ref_scales)
        assert torch.equal(got_blocks, ref_blocks)
