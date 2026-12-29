# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared byte-level layout definitions for packed DSA/MLA quantized KV caches.

Covers:
- ``hif8_ds_mla`` / ``swa_hif8_576``: HiFloat8 latent caches (576B Full-Quant
  or 656B scaled HiF8 + BF16 RoPE).
- ``mxfp4_ds_mla``: MXFP4 (E2M1) main latent + E8M0 scales + BF16 RoPE (400B),
  with BF16 (256B) or QLIv2-MXFP8 (132B) indexer keys.
- ``tq4_ds_mla``: TurboQuant 4-bit latent + INT8 RoPE + FP16 norm/scale (324B),
  with INT8 Lightning Indexer keys (130B).
"""

from __future__ import annotations

from typing import Any

# Quantized DSA/MLA KV cache dtype identifiers.
HIF8_DS_MLA = "hif8_ds_mla"
SWA_HIF8_576 = "swa_hif8_576"
MXFP4_DS_MLA = "mxfp4_ds_mla"
TQ4_DS_MLA = "tq4_ds_mla"

ASCEND_DSA_QUANT_CACHE_DTYPES = (
    HIF8_DS_MLA,
    SWA_HIF8_576,
    MXFP4_DS_MLA,
    TQ4_DS_MLA,
)

# Full-Quant HiFloat8: 512B latent + 64B RoPE (no separate scales).
HIF8_FULL_QUANT_SLOT_BYTES = 512 + 64
# INT8 and scaled HiF8: 512B latent + four FP32 scales + BF16 RoPE.
KV8_BF16_ROPE_SLOT_BYTES = 512 + 4 * 4 + 64 * 2

# TurboQuant 4-bit + Sink wire format:
# 512 four-bit latent codes (256B) + INT8 RoPE (64B) + FP16 latent norm (2B) + FP16 RoPE scale (2B).
TQ4_KV_SLOT_BYTES = 512 // 2 + 64 + 2 + 2
# Ascend A3 INT8 Lightning Indexer stores one INT8 key (128B) and one FP16 scale (2B) per token.
INT8_INDEXER_KEY_BYTES = 128
INT8_INDEXER_SCALE_BYTES = 2

# MXFP4 DSA MLA layout: 512 E2M1 values (256B) + 16 E8M0 scales (16B) + BF16 RoPE (128B) = 400B.
MXFP4_KV_NOPE_BYTES = 512 // 2
MXFP4_KV_SCALE_BYTES = 512 // 32
MXFP4_KV_ROPE_BYTES = 64 * 2
MXFP4_KV_SLOT_BYTES = MXFP4_KV_NOPE_BYTES + MXFP4_KV_SCALE_BYTES + MXFP4_KV_ROPE_BYTES
# ScatterNdUpdate accepts BF16, so the 400-byte slot is viewed as 200 BF16 elements.
MXFP4_KV_SLOT_BF16 = MXFP4_KV_SLOT_BYTES // 2

# BF16 MLA baseline dimensions and indexer widths.
BF16_MLA_DIM = 512 + 64
INDEXER_HEAD_DIM = 128
BF16_INDEXER_BYTES = INDEXER_HEAD_DIM * 2
# QLIv2 MXFP8 indexer: 128 MXFP8 bytes + four E8M0 scales.
QLI_MXFP8_KEY_BYTES = 128
QLI_MXFP8_SCALE_BYTES = 128 // 32


def is_hif8_kv_cache_dtype(cache_dtype: str | None) -> bool:
    return cache_dtype in (HIF8_DS_MLA, SWA_HIF8_576)


def is_mxfp4_kv_cache_dtype(cache_dtype: str | None) -> bool:
    return cache_dtype == MXFP4_DS_MLA


def is_tq4_ds_mla_dtype(cache_dtype: str | None) -> bool:
    return cache_dtype == TQ4_DS_MLA


def check_tq4_kv_cache_layout(cache_dtype: str | None, kv_cache_config: Any) -> None:
    """Reject interleaved multi-layer KV tensors (nonzero block_stride) for TQ4."""
    if cache_dtype == TQ4_DS_MLA and any(
        getattr(tensor, "block_stride", 0) for tensor in kv_cache_config.kv_cache_tensors
    ):
        raise ValueError(
            "tq4_ds_mla does not support interleaved KV cache tensors (nonzero block_stride). "
            "Use independent physical pages for each layer."
        )


def align_tq4_page_bytes(page_bytes: int, block_size: int) -> int:
    """Return the 32-byte DMA-aligned page stride required by the fused TQ4 A3 reader."""
    if block_size != 256:
        raise ValueError(f"Fused TQ4 requires 256-token blocks, got block_size={block_size}")
    return (int(page_bytes) + 31) // 32 * 32


def _get_additional_opt(additional_config: dict[str, Any] | None, key: str, default: bool = False) -> bool:
    if not additional_config:
        return default
    if key in additional_config:
        return bool(additional_config[key])
    opt = additional_config.get("operator_opt_config")
    if isinstance(opt, dict) and key in opt:
        return bool(opt[key])
    return default


def qli_v2_mxfp8_enabled(additional_config: dict[str, Any] | None = None) -> bool:
    """Return True when QLIv2-MXFP8 indexer quantization is enabled."""
    return _get_additional_opt(additional_config, "use_quant_lightning_indexer_v2", False)


def fqsfa_hif8_576_enabled(
    cache_dtype: str | None = HIF8_DS_MLA,
    additional_config: dict[str, Any] | None = None,
) -> bool:
    """Return True when ``hif8_ds_mla`` uses native 576-byte Full-Quant HiFloat8 KV pages."""
    if cache_dtype != HIF8_DS_MLA:
        return False
    return _get_additional_opt(additional_config, "enable_fqsfa", False) and not _get_additional_opt(
        additional_config, "enable_precision_strong_consistency", False
    )


def fqswa_hif8_576_enabled(
    cache_dtype: str | None = None,
    sliding_window: int | None = 0,
    additional_config: dict[str, Any] | None = None,
) -> bool:
    """Return True when windowed SWA layers use native 576-byte Full-Quant HiFloat8 KV pages."""
    if cache_dtype == SWA_HIF8_576:
        return sliding_window is not None
    return bool(
        sliding_window is not None
        and cache_dtype not in ("int8_ds_mla", TQ4_DS_MLA, "swa_tq4")
        and _get_additional_opt(additional_config, "enable_fqswa", False)
        and _get_additional_opt(additional_config, "use_noncontiguous_kv", False)
        and not _get_additional_opt(additional_config, "enable_precision_strong_consistency", False)
    )


def tight_dsa_token_bytes(
    cache_dtype: str | None,
    additional_config: dict[str, Any] | None = None,
) -> int | None:
    """Return packed per-token byte width (latent + indexer) for tight DSA layouts.

    - ``tq4_ds_mla``: 324B latent + 130B INT8 indexer = 454B.
    - ``mxfp4_ds_mla``: 400B latent + (132B QLIv2-MXFP8 or 256B BF16 indexer) = 532B or 656B.
    - ``hif8_ds_mla``: 576B (Full-Quant) or 656B (scaled HiF8) latent + indexer bytes.
    - ``swa_hif8_576``: 576B Full-Quant HiFloat8 SWA slot (no indexer).
    """
    if cache_dtype == TQ4_DS_MLA:
        return TQ4_KV_SLOT_BYTES + INT8_INDEXER_KEY_BYTES + INT8_INDEXER_SCALE_BYTES
    if cache_dtype == MXFP4_DS_MLA:
        indexer_bytes = (
            QLI_MXFP8_KEY_BYTES + QLI_MXFP8_SCALE_BYTES
            if qli_v2_mxfp8_enabled(additional_config)
            else BF16_INDEXER_BYTES
        )
        return MXFP4_KV_SLOT_BYTES + indexer_bytes
    if cache_dtype == HIF8_DS_MLA:
        latent_bytes = (
            HIF8_FULL_QUANT_SLOT_BYTES
            if fqsfa_hif8_576_enabled(cache_dtype, additional_config)
            else KV8_BF16_ROPE_SLOT_BYTES
        )
        indexer_bytes = (
            QLI_MXFP8_KEY_BYTES + QLI_MXFP8_SCALE_BYTES
            if qli_v2_mxfp8_enabled(additional_config)
            else BF16_INDEXER_BYTES
        )
        return latent_bytes + indexer_bytes
    if cache_dtype == SWA_HIF8_576:
        return HIF8_FULL_QUANT_SLOT_BYTES
    return None
