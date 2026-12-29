# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TurboQuant 4-bit + Attention Sink (TQ4) KV cache encoding and fused attention.

Provides the 324-byte packed TQ4 wire format (512 4-bit Lloyd-Max codes +
INT8 RoPE + FP16 latent norm + FP16 RoPE scale), Hadamard rotation for queries
and learned attention sinks, sequence-parallel encode/scatter helpers, and the
fused sparse attention + BF16 sink softmax entry point.
"""

from __future__ import annotations

import math
import struct

import torch

from vllm_ascend.attention.dsa_cache_dtype import TQ4_KV_SLOT_BYTES

# Write modes matching the fused AscendC kv_turbo_quant_rmsnorm_rope_cache op.
WRITE_PAGED = 0
WRITE_DENSE = 1
WRITE_SCATTER = 2

# 16-level Lloyd-Max centroids (low nibble first), shared with the fused QSFA reader.
TQ4_CENTROIDS = (
    -0.12091285,
    -0.09111122,
    -0.07112455,
    -0.05513602,
    -0.04132067,
    -0.02874970,
    -0.01700489,
    -0.00568677,
    +0.00547294,
    +0.01680406,
    +0.02857605,
    +0.04108622,
    +0.05492980,
    +0.07101817,
    +0.09115373,
    +0.12037795,
)


def _fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def build_tq4_bounds(device: torch.device | str) -> torch.Tensor:
    """Round the 16 centroids to FP32 before computing the 15 encoder thresholds."""
    codes = tuple(map(_fp32, TQ4_CENTROIDS))
    bounds = [_fp32((a + b) * 0.5) for a, b in zip(codes, codes[1:])]
    return torch.tensor(bounds, device=device, dtype=torch.float32)


def _custom_op(name: str):
    ops = getattr(torch, "ops", None)
    custom = getattr(ops, "custom", None) if ops is not None else None
    return getattr(custom, name, None)


def _fwht_reference(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform reference along the last dimension."""
    dim = x.shape[-1]
    if dim == 0 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard transform requires power-of-2 dim, got {dim}")
    h = x.to(torch.float32)
    step = 1
    while step < dim:
        h = h.view(*x.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.stack((a + b, a - b), dim=-2).reshape_as(x.to(torch.float32))
        step <<= 1
    return (h / math.sqrt(dim)).to(x.dtype)


def hadamard_rotate(
    x: torch.Tensor,
    rope: torch.Tensor | None = None,
    *,
    inverse: bool = False,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply AscendC Hadamard rotation when available, else orthonormal FWHT reference."""
    op = _custom_op("npu_ai_infra_hadamard_transform")
    if op is not None and x.device.type != "cpu":
        if rope is not None:
            return op(x, rope)
        if weight is not None:
            return op(x, inverse=inverse, weight=weight)
        if inverse:
            return op(x, inverse=True)
        return op(x)

    # Pure-PyTorch fallback (orthonormal FWHT is self-inverse).
    rotated = _fwht_reference(x)
    if rope is not None:
        return torch.cat((rotated, rope), dim=-1)
    if weight is not None:
        return torch.einsum("thk,hkd->thd", rotated.to(torch.float32), weight.to(torch.float32)).to(x.dtype)
    return rotated


def prepare_tq4_sink(nope: torch.Tensor, rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate the learned sink latent once. K and V share it, while K-RoPE stays BF16."""
    value = hadamard_rotate(nope.reshape(-1, 512)).view_as(nope)
    return torch.cat((value, rope), dim=-1), value


def _cache_view(cache: torch.Tensor) -> torch.Tensor:
    """Validate and squeeze [pages, block_size, 1, 324] -> [pages, block_size, 324]."""
    if cache.ndim == 4 and cache.shape[2] == 1:
        cache = cache.squeeze(2)
    has_packed_shape = cache.ndim == 3 and cache.shape[-1] == TQ4_KV_SLOT_BYTES
    if not has_packed_shape or cache.stride(-1) != 1 or cache.dtype != torch.int8:
        raise ValueError(f"Expected paged int8 cache with packed {TQ4_KV_SLOT_BYTES}-byte TQ4 rows")
    return cache


def _rows(x: torch.Tensor, width: int) -> torch.Tensor:
    if x.shape[-1] != width:
        raise ValueError(f"Expected last dimension {width}, got {x.shape}")
    return x.reshape(-1, width)


def write_tq4_kv(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor | None,
    epsilon: float,
    rope_interleave: bool,
    *,
    bounds: torch.Tensor,
) -> None:
    """Encode directly into paged TQ4 KV cache, or dense local rows before all-gather."""
    dense = slots is None
    op = _custom_op("npu_ai_infra_kv_turbo_quant_rmsnorm_rope_cache")
    if op is None:
        raise RuntimeError(
            "AscendC op torch.ops.custom.npu_ai_infra_kv_turbo_quant_rmsnorm_rope_cache is not loaded"
        )
    op(
        _rows(kv, 576),
        gamma.reshape(512),
        _rows(cos, 64),
        _rows(sin, 64),
        cache if dense else _cache_view(cache),
        None if dense else slots.reshape(-1),
        bounds,
        epsilon,
        rope_interleave,
        mode=WRITE_DENSE if dense else WRITE_PAGED,
    )


def encode_local_rows(
    kv: torch.Tensor,
    gamma: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    epsilon: float,
    rope_interleave: bool,
    bounds: torch.Tensor,
) -> torch.Tensor:
    """Encode dense local TQ4 rows before SP all-gather, without a slot tensor."""
    rows = torch.empty((kv.shape[0], TQ4_KV_SLOT_BYTES), dtype=torch.int8, device=kv.device)
    write_tq4_kv(kv, gamma, cos, sin, rows, None, epsilon, rope_interleave, bounds=bounds)
    return rows


def scatter_global_rows(rows: torch.Tensor, slots: torch.Tensor, cache: torch.Tensor) -> None:
    """Scatter already-encoded TQ4 rows into their paged slots without re-quantizing."""
    op = _custom_op("npu_ai_infra_kv_turbo_quant_rmsnorm_rope_cache")
    if op is None:
        raise RuntimeError(
            "AscendC op torch.ops.custom.npu_ai_infra_kv_turbo_quant_rmsnorm_rope_cache is not loaded"
        )
    slots = slots.reshape(-1)[: rows.shape[0]]
    op(
        rows,
        None,
        None,
        None,
        _cache_view(cache),
        slots,
        None,
        0.0,
        False,
        mode=WRITE_SCATTER,
    )


def rotate_query(query: torch.Tensor, query_rope: torch.Tensor) -> torch.Tensor:
    """Rotate [T, H, 512] query latent and concatenate with [T, H, 64] query_rope."""
    return hadamard_rotate(
        query.reshape(-1, 512),
        query_rope.reshape(-1, 64).contiguous(),
    ).view(*query.shape[:2], 576)


def wait_for_query(prepared_query: tuple[torch.Tensor, object] | None) -> torch.Tensor | None:
    """Synchronize a query rotated on a side stream back onto the current NPU stream."""
    if prepared_query is None:
        return None
    rotated, ready = prepared_query
    main = torch.npu.current_stream()
    ready.wait(main)  # type: ignore[attr-defined]
    rotated.record_stream(main)
    return rotated


def tq4_attention(
    query: torch.Tensor,
    packed_cache: torch.Tensor,
    sparse_indices: torch.Tensor,
    block_table: torch.Tensor,
    query_cumlens: torch.Tensor,
    seq_lens: torch.Tensor,
    scale_value: float,
    *,
    query_rope: torch.Tensor,
    rotated_sink: tuple[torch.Tensor, torch.Tensor],
    rotated_query: torch.Tensor | None = None,
    cp_v_weight: torch.Tensor | None = None,
    absolute_swa512: bool = False,
) -> torch.Tensor:
    """Jointly normalize sparse TQ4 keys and BF16 sinks in one fused softmax.

    When ``cp_v_weight`` is supplied, fuses the inverse Hadamard transform and
    V projection to return ``[T, H * Dv]`` directly instead of ``[T, H, 512]``.
    """
    if query.ndim != 3 or query.shape[-1] != 512 or query.dtype != torch.bfloat16:
        raise ValueError("TQ4 requires a [T,H,512] BF16 query")
    if (
        query_rope.shape != (*query.shape[:2], 64)
        or query_rope.dtype != query.dtype
        or query_rope.device != query.device
    ):
        raise ValueError("Expected BF16 query_rope [T,H,64] on the query device")
    if query.shape[0] == 0 or query_cumlens.numel() == 0:
        if cp_v_weight is not None:
            return query.new_zeros((query.shape[0], query.shape[1] * cp_v_weight.shape[-1]))
        return query.new_zeros(query.shape)

    if rotated_query is None:
        rotated_query = rotate_query(query, query_rope)
    elif (
        rotated_query.shape != (*query.shape[:2], 576)
        or rotated_query.device != query.device
        or rotated_query.dtype != query.dtype
    ):
        raise ValueError("Invalid pre-rotated TQ4 query")

    op = _custom_op("npu_ai_infra_kv_turbo_quant_sparse_flash_attention_sink")
    if op is None:
        raise RuntimeError(
            "AscendC op torch.ops.custom.npu_ai_infra_kv_turbo_quant_sparse_flash_attention_sink is not loaded"
        )

    output = op(
        rotated_query,
        _cache_view(packed_cache).unsqueeze(2),
        sparse_indices.to(torch.int32).contiguous(),
        block_table.to(torch.int32).contiguous(),
        query_cumlens.to(torch.int32).contiguous(),
        seq_lens.to(torch.int32).contiguous(),
        rotated_sink[0],
        rotated_sink[1],
        scale_value,
        absolute_swa512,
    )
    del rotated_query
    if cp_v_weight is not None:
        return hadamard_rotate(output, inverse=True, weight=cp_v_weight).flatten(1)
    return hadamard_rotate(output.reshape(-1, 512), inverse=True).view_as(output)
