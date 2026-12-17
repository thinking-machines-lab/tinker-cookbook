"""INT4 group-quantized weight packing and unpacking.

Supports the compressed-tensors ``pack-quantized`` format used by models like
Kimi K2.5.  In this format, eight 4-bit signed integers (range [−8, 7]) are
packed into a single ``int32`` from LSB to MSB.

Key conventions (matching compressed-tensors / vLLM):

- **Packing**: value[0] occupies bits [0:4], value[1] bits [4:8], …, value[7]
  bits [28:32].
- **Scale**: one ``bfloat16`` scale per group of ``group_size`` consecutive
  elements along the last dimension.  Dequant formula:
  ``float_val = int4_val * scale``.
- **Shape**: the ``weight_shape`` tensor stores the original ``[out_dim, in_dim]``
  dimensions as an ``int32`` vector.
"""

from __future__ import annotations

import sys

import torch

# Keep per-strip float32 working set within ~4 MiB (L2/L3 cache) on CPU.
_CPU_QUANT_CHUNK_ELEMENTS = 1 << 20


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack INT4 values from an I32 packed tensor.

    Args:
        packed: Shape ``(rows, packed_cols)`` with dtype ``int32``.
            Each element holds 8 signed 4-bit values.

    Returns:
        ``int8`` tensor of shape ``(rows, packed_cols * 8)`` with values in
        [−8, 7].
    """
    rows, packed_cols = packed.shape
    if rows == 0 or packed_cols == 0:
        return torch.empty((rows, packed_cols * 8), dtype=torch.int8, device=packed.device)

    if sys.byteorder != "little" or packed.dtype != torch.int32:
        shifts = torch.arange(0, 32, 4, device=packed.device, dtype=torch.int32)
        nibbles = (packed.unsqueeze(-1) >> shifts) & 0xF
        nibbles = torch.where(nibbles >= 8, nibbles - 16, nibbles)
        return nibbles.reshape(rows, packed_cols * 8).to(torch.int8)

    raw_u8 = packed.contiguous().view(torch.uint8)
    raw_i8 = raw_u8.view(torch.int8)
    out = torch.empty((rows, packed_cols * 8), dtype=torch.int8, device=packed.device)
    # Sign-extend low nibble via unsigned left shift then arithmetic right shift,
    # reusing the single temporary buffer for the high nibble.
    tmp = raw_u8.bitwise_left_shift(4).view(torch.int8)
    tmp.bitwise_right_shift_(4)
    out[:, 0::2] = tmp
    torch.bitwise_right_shift(raw_i8, 4, out=tmp)
    out[:, 1::2] = tmp
    return out


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed INT4 values (range [−8, 7]) into I32 packed format.

    Args:
        values: Shape ``(rows, cols)`` with cols divisible by 8.
            Values must be in [−8, 7].

    Returns:
        ``int32`` tensor of shape ``(rows, cols // 8)``.
    """
    rows, cols = values.shape
    if cols % 8 != 0:
        raise ValueError(f"cols ({cols}) must be divisible by 8")
    if rows == 0 or cols == 0:
        return torch.empty((rows, cols // 8), dtype=torch.int32, device=values.device)

    if sys.byteorder != "little":
        unsigned = values.to(torch.int32) & 0xF
        unsigned = unsigned.reshape(rows, cols // 8, 8)
        shifts = torch.arange(0, 32, 4, device=values.device, dtype=torch.int32)
        return (unsigned << shifts).sum(dim=-1).to(torch.int32)

    if values.dtype == torch.int8:
        u8 = values.contiguous().view(torch.uint8)
    elif values.dtype == torch.uint8:
        u8 = values.contiguous()
    else:
        u8 = (values.to(torch.int32) & 0xF).to(torch.uint8).contiguous()

    pairs = u8.reshape(rows, cols // 2, 2)
    packed_u8 = pairs[:, :, 0].bitwise_and(0x0F)
    packed_u8.bitwise_or_(pairs[:, :, 1].bitwise_left_shift(4))
    return packed_u8.view(torch.int32)


def dequantize_int4_group(
    packed: torch.Tensor,
    scale: torch.Tensor,
    original_shape: tuple[int, int],
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize INT4 group-quantized packed weights to bfloat16.

    Args:
        packed: I32 packed tensor, shape ``(out_dim, in_dim // 8)``.
        scale: BF16 per-group scale, shape ``(out_dim, in_dim // group_size)``.
        original_shape: ``(out_dim, in_dim)`` — the original weight dimensions.
        group_size: Number of elements per quantization group (default 32).

    Returns:
        BF16 tensor of shape ``original_shape``.
    """
    out_dim, in_dim = original_shape
    if out_dim == 0 or in_dim == 0:
        return torch.empty((out_dim, in_dim), dtype=torch.bfloat16, device=packed.device)

    unpacked = unpack_int4(packed)  # (out_dim, packed_cols * 8)
    if unpacked.shape[1] != in_dim:
        unpacked = unpacked[:, :in_dim]

    if scale.dtype == torch.bfloat16:
        # Every int4 value in [-8, 7] is exact in bfloat16, so multiplying in
        # bfloat16 matches float32 multiply + cast to bfloat16 bit-for-bit.
        dequantized = unpacked.to(
            dtype=torch.bfloat16,
            memory_format=torch.contiguous_format,
        ).reshape(out_dim, -1, group_size)
        dequantized.mul_(scale.unsqueeze(-1))
        return dequantized.reshape(out_dim, in_dim)

    dequantized = unpacked.to(
        dtype=torch.float32,
        memory_format=torch.contiguous_format,
    ).reshape(out_dim, -1, group_size)
    dequantized.mul_(scale.unsqueeze(-1).float())
    return dequantized.reshape(out_dim, in_dim).to(torch.bfloat16)


def _quantize_int4_chunk(
    chunk: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D slice of rows to packed INT4 and BF16 group scales."""
    rows, in_dim = chunk.shape
    grouped = chunk.to(
        dtype=torch.float32,
        copy=True,
        memory_format=torch.contiguous_format,
    ).reshape(rows, -1, group_size)
    gmin, gmax = grouped.aminmax(dim=-1)
    scale = (torch.maximum(gmax, -gmin) / 7.0).clamp_(min=1e-12)
    grouped.div_(scale.unsqueeze(-1)).round_().clamp_(-8, 7)
    packed = pack_int4(grouped.to(torch.int8).reshape(rows, in_dim))
    return packed, scale.to(torch.bfloat16)


def quantize_int4_group(
    tensor: torch.Tensor,
    group_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float tensor to INT4 with symmetric group quantization.

    Args:
        tensor: 2D float/bfloat16 tensor of shape ``(out_dim, in_dim)``.
            ``in_dim`` must be divisible by ``group_size``.
        group_size: Number of elements per quantization group (default 32).

    Returns:
        Tuple of ``(packed, scale)`` where:
        - ``packed``: I32 tensor of shape ``(out_dim, in_dim // 8)``
        - ``scale``: BF16 tensor of shape ``(out_dim, in_dim // group_size)``
    """
    out_dim, in_dim = tensor.shape
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim ({in_dim}) must be divisible by group_size ({group_size})")
    if in_dim % 8 != 0:
        raise ValueError(f"cols ({in_dim}) must be divisible by 8")
    if out_dim == 0 or in_dim == 0:
        return (
            torch.empty((out_dim, in_dim // 8), dtype=torch.int32, device=tensor.device),
            torch.empty(
                (out_dim, in_dim // group_size), dtype=torch.bfloat16, device=tensor.device
            ),
        )

    if tensor.device.type != "cpu" or out_dim * in_dim <= _CPU_QUANT_CHUNK_ELEMENTS:
        return _quantize_int4_chunk(tensor, group_size)

    chunk_rows = max(1, _CPU_QUANT_CHUNK_ELEMENTS // in_dim)
    packed = torch.empty((out_dim, in_dim // 8), dtype=torch.int32, device=tensor.device)
    scale = torch.empty(
        (out_dim, in_dim // group_size),
        dtype=torch.bfloat16,
        device=tensor.device,
    )
    for start in range(0, out_dim, chunk_rows):
        end = min(start + chunk_rows, out_dim)
        packed[start:end], scale[start:end] = _quantize_int4_chunk(
            tensor[start:end],
            group_size,
        )
    return packed, scale
