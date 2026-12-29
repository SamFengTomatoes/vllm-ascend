# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for HiFloat8, MXFP4, and TurboQuant+Sink DSA KV cache quantization."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.attention.dsa_cache_dtype as dsa_dtype_mod
import vllm_ascend.quantization.methods.kv_cache.turboquant.tq4_sink as tq4_mod


def test_dsa_cache_dtype_byte_sizes_and_tight_token_bytes() -> None:
    assert dsa_dtype_mod.HIF8_FULL_QUANT_SLOT_BYTES == 576
    assert dsa_dtype_mod.KV8_BF16_ROPE_SLOT_BYTES == 656
    assert dsa_dtype_mod.MXFP4_KV_SLOT_BYTES == 400
    assert dsa_dtype_mod.MXFP4_KV_SLOT_BF16 == 200
    assert dsa_dtype_mod.TQ4_KV_SLOT_BYTES == 324

    # TQ4: 324B latent + 130B INT8 indexer = 454B.
    assert dsa_dtype_mod.tight_dsa_token_bytes("tq4_ds_mla") == 454

    # MXFP4: 400B latent + 256B BF16 indexer (default) or 132B QLIv2-MXFP8 indexer.
    assert dsa_dtype_mod.tight_dsa_token_bytes("mxfp4_ds_mla") == 656
    assert (
        dsa_dtype_mod.tight_dsa_token_bytes(
            "mxfp4_ds_mla", {"use_quant_lightning_indexer_v2": True}
        )
        == 532
    )

    # HiFloat8: scaled (656B) vs Full-Quant (576B), with BF16 or QLIv2-MXFP8 indexer.
    assert dsa_dtype_mod.tight_dsa_token_bytes("hif8_ds_mla") == 656 + 256
    assert (
        dsa_dtype_mod.tight_dsa_token_bytes("hif8_ds_mla", {"enable_fqsfa": True})
        == 576 + 256
    )
    assert (
        dsa_dtype_mod.tight_dsa_token_bytes(
            "hif8_ds_mla",
            {"enable_fqsfa": True, "use_quant_lightning_indexer_v2": True},
        )
        == 576 + 132
    )
    assert dsa_dtype_mod.tight_dsa_token_bytes("swa_hif8_576") == 576
    assert dsa_dtype_mod.tight_dsa_token_bytes("auto") is None


def test_hif8_feature_gates_respect_precision_strong_consistency() -> None:
    assert (
        dsa_dtype_mod.fqsfa_hif8_576_enabled("hif8_ds_mla", {"enable_fqsfa": True})
        is True
    )
    assert (
        dsa_dtype_mod.fqsfa_hif8_576_enabled(
            "hif8_ds_mla",
            {"enable_fqsfa": True, "enable_precision_strong_consistency": True},
        )
        is False
    )
    assert dsa_dtype_mod.fqsfa_hif8_576_enabled("mxfp4_ds_mla", {"enable_fqsfa": True}) is False

    assert dsa_dtype_mod.fqswa_hif8_576_enabled("swa_hif8_576", sliding_window=512) is True
    assert dsa_dtype_mod.fqswa_hif8_576_enabled("swa_hif8_576", sliding_window=None) is False
    assert (
        dsa_dtype_mod.fqswa_hif8_576_enabled(
            "hif8_ds_mla",
            sliding_window=512,
            additional_config={"enable_fqswa": True, "use_noncontiguous_kv": True},
        )
        is True
    )
    assert (
        dsa_dtype_mod.fqswa_hif8_576_enabled(
            "tq4_ds_mla",
            sliding_window=512,
            additional_config={"enable_fqswa": True, "use_noncontiguous_kv": True},
        )
        is False
    )


def test_tq4_layout_checks_and_page_alignment() -> None:
    assert dsa_dtype_mod.align_tq4_page_bytes(324 * 256, 256) == 324 * 256
    assert dsa_dtype_mod.align_tq4_page_bytes(33, 256) == 64
    with pytest.raises(ValueError, match="256-token blocks"):
        dsa_dtype_mod.align_tq4_page_bytes(324 * 128, 128)

    ok_cfg = SimpleNamespace(kv_cache_tensors=[SimpleNamespace(block_stride=0)])
    dsa_dtype_mod.check_tq4_kv_cache_layout("tq4_ds_mla", ok_cfg)

    bad_cfg = SimpleNamespace(kv_cache_tensors=[SimpleNamespace(block_stride=1024)])
    with pytest.raises(ValueError, match="interleaved KV cache tensors"):
        dsa_dtype_mod.check_tq4_kv_cache_layout("tq4_ds_mla", bad_cfg)
    # Non-TQ4 dtypes ignore the TQ4 restriction.
    dsa_dtype_mod.check_tq4_kv_cache_layout("mxfp4_ds_mla", bad_cfg)


def test_tq4_bounds_and_hadamard_roundtrip() -> None:
    bounds = tq4_mod.build_tq4_bounds("cpu")
    assert bounds.shape == (15,)
    assert bounds.dtype == torch.float32
    assert bool(torch.all(bounds[1:] > bounds[:-1]))

    # Orthonormal FWHT is self-inverse on 512-d vectors.
    torch.manual_seed(0)
    x = torch.randn(4, 512, dtype=torch.float32)
    y = tq4_mod.hadamard_rotate(x)
    x_rec = tq4_mod.hadamard_rotate(y, inverse=True)
    torch.testing.assert_close(x_rec, x, atol=1e-4, rtol=1e-4)

    # prepare_tq4_sink rotates nope and keeps BF16 rope intact.
    nope = torch.randn(2, 512, dtype=torch.bfloat16)
    rope = torch.randn(2, 64, dtype=torch.bfloat16)
    sink_k, sink_v = tq4_mod.prepare_tq4_sink(nope, rope)
    assert sink_k.shape == (2, 576)
    assert sink_v.shape == (2, 512)
    torch.testing.assert_close(sink_k[:, 512:], rope)
    torch.testing.assert_close(sink_k[:, :512], sink_v)


def test_tq4_attention_validation_empty_and_fused_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    q = torch.randn(2, 4, 512, dtype=torch.bfloat16)
    q_rope = torch.randn(2, 4, 64, dtype=torch.bfloat16)
    packed = torch.zeros((2, 16, 1, tq4_mod.TQ4_KV_SLOT_BYTES), dtype=torch.int8)
    sink = (torch.zeros((1, 576), dtype=torch.bfloat16), torch.zeros((1, 512), dtype=torch.bfloat16))
    indices = torch.zeros((2, 8), dtype=torch.int32)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    q_cumlens = torch.tensor([2], dtype=torch.int32)
    seq_lens = torch.tensor([2], dtype=torch.int32)

    # Empty batch returns zero tensor without invoking custom op.
    empty_q = torch.empty((0, 4, 512), dtype=torch.bfloat16)
    empty_rope = torch.empty((0, 4, 64), dtype=torch.bfloat16)
    out_empty = tq4_mod.tq4_attention(
        empty_q, packed, indices, bt, torch.empty(0, dtype=torch.int32), seq_lens, 1.0,
        query_rope=empty_rope, rotated_sink=sink,
    )
    assert out_empty.shape == (0, 4, 512)

    # Bad query dtype raises ValueError.
    with pytest.raises(ValueError, match="BF16 query"):
        tq4_mod.tq4_attention(
            q.to(torch.float32), packed, indices, bt, q_cumlens, seq_lens, 1.0,
            query_rope=q_rope, rotated_sink=sink,
        )

    # Mock fused AscendC op and verify invocation + inverse Hadamard + optional cp_v_weight.
    fake_out = torch.randn(2, 4, 512, dtype=torch.bfloat16)
    fake_op = MagicMock(return_value=fake_out)
    monkeypatch.setattr(
        tq4_mod,
        "_custom_op",
        lambda name: fake_op if name == "npu_ai_infra_kv_turbo_quant_sparse_flash_attention_sink" else None,
    )

    out = tq4_mod.tq4_attention(
        q, packed, indices, bt, q_cumlens, seq_lens, 0.125,
        query_rope=q_rope, rotated_sink=sink, absolute_swa512=True,
    )
    assert out.shape == (2, 4, 512)
    fake_op.assert_called_once()
    assert fake_op.call_args.args[0].shape == (2, 4, 576)
    assert fake_op.call_args.args[-1] is True

    # With cp_v_weight: fused inverse rotation + V projection returns [T, H * Dv].
    cp_w = torch.randn(4, 512, 128, dtype=torch.bfloat16)
    out_cp = tq4_mod.tq4_attention(
        q, packed, indices, bt, q_cumlens, seq_lens, 0.125,
        query_rope=q_rope, rotated_sink=sink, cp_v_weight=cp_w,
    )
    assert out_cp.shape == (2, 4 * 128)
