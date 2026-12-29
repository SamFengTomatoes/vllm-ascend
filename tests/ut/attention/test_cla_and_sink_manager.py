# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for Cross-Layer Attention (CLA) KV sharing and Attention Sink block reservation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import vllm_ascend.attention.cla as cla_mod
from vllm_ascend.attention.cla import (
    CLAOutputGate,
    CLAReuseLayerMixin,
    compute_cla_swa_padded_page_size,
    get_cla_mapping,
    resolve_cla_kv_sharing_target,
    resolve_cla_swa_layer_name,
)
from vllm_ascend.core.single_type_kv_cache_manager import (
    AscendSinkFullAttentionManager,
    reserve_sink_blocks,
)


def test_get_cla_mapping_valid_and_invalid() -> None:
    cfg = SimpleNamespace(
        num_hidden_layers=8,
        cla_explicit_mapping=[[0, 1, 2], [4, 5]],
    )
    assert get_cla_mapping(cfg) == {1: 0, 2: 0, 5: 4}

    cfg_dict = SimpleNamespace(
        num_hidden_layers=6,
        cla_explicit_mapping={0: 1, 2: 3},
    )
    assert get_cla_mapping(cfg_dict) == {1: 0, 3: 2}

    cfg_empty = SimpleNamespace(num_hidden_layers=6)
    assert get_cla_mapping(cfg_empty) == {}

    # Duplicate reuse layer rejected.
    with pytest.raises(ValueError, match="Duplicate CLA reuse layer"):
        get_cla_mapping(SimpleNamespace(num_hidden_layers=6, cla_explicit_mapping=[[0, 2], [1, 2]]))

    # Out-of-range layer index rejected.
    with pytest.raises(ValueError, match="0 <= source < reuse < num_hidden_layers"):
        get_cla_mapping(SimpleNamespace(num_hidden_layers=4, cla_explicit_mapping=[[0, 4]]))

    # Single-element or non-int group rejected.
    with pytest.raises(ValueError, match="Invalid cla_explicit_mapping"):
        get_cla_mapping(SimpleNamespace(num_hidden_layers=4, cla_explicit_mapping=[[0]]))
    with pytest.raises(ValueError, match="Invalid cla_explicit_mapping"):
        get_cla_mapping(SimpleNamespace(num_hidden_layers=4, cla_explicit_mapping=[[0, "1"]]))


def test_cla_naming_and_padded_page_size() -> None:
    assert (
        resolve_cla_kv_sharing_target("model.layers.3.self_attn", source_layer_idx=1)
        == "model.layers.1.self_attn.attn"
    )
    cfg = SimpleNamespace(
        num_hidden_layers=64,
        num_nextn_predict_layers=2,
        index_topk=512,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
    )
    assert (
        resolve_cla_swa_layer_name("model.layers.3.self_attn", cfg, layer_idx=3)
        == "model.cla_swa_layers.69.attn"
    )

    # Dense (non-DSA) model needs no padding.
    dense_cfg = SimpleNamespace(index_topk=0)
    assert compute_cla_swa_padded_page_size(dense_cfg, SimpleNamespace(block_size=128)) is None

    # BF16 DSA: (512 + 64 + 128) * 2 * 128.
    assert (
        compute_cla_swa_padded_page_size(
            cfg, SimpleNamespace(block_size=128, cache_dtype="auto"), kv_dtype_size=2
        )
        == 128 * 704 * 2
    )
    # MXFP4 DSA: 128 * 656 (BF16 indexer) or 128 * 532 (QLIv2-MXFP8).
    assert (
        compute_cla_swa_padded_page_size(
            cfg, SimpleNamespace(block_size=128, cache_dtype="mxfp4_ds_mla")
        )
        == 128 * 656
    )
    assert (
        compute_cla_swa_padded_page_size(
            cfg,
            SimpleNamespace(block_size=128, cache_dtype="mxfp4_ds_mla"),
            additional_config={"use_quant_lightning_indexer_v2": True},
        )
        == 128 * 532
    )
    # HiFloat8 Full-Quant & TQ4.
    assert (
        compute_cla_swa_padded_page_size(
            cfg,
            SimpleNamespace(block_size=256, cache_dtype="tq4_ds_mla"),
        )
        == 256 * 454
    )


def test_cla_output_gate_forward_and_tp_slice(monkeypatch: pytest.MonkeyPatch) -> None:
    # Full heads (disable_tp=True).
    gate = CLAOutputGate(hidden_size=8, num_heads=4, num_local_heads=4, disable_tp=True)
    with torch.no_grad():
        gate.w_gate.weight.zero_()  # sigmoid(0) == 0.5
    x = torch.randn(3, 8)
    attn_out = torch.ones(3, 4 * 6)
    y = gate(x, attn_out)
    assert y.shape == (3, 4 * 6)
    torch.testing.assert_close(y, torch.full((3, 4 * 6), 0.5))

    # Replicated gate sliced to TP rank 1's local heads (heads 2..3).
    monkeypatch.setattr(cla_mod, "_get_tp_rank_in_group", lambda: 1)
    gate_tp = CLAOutputGate(hidden_size=4, num_heads=4, num_local_heads=2, disable_tp=True)
    with torch.no_grad():
        gate_tp.w_gate.weight.zero_()
        # Set bias-free weights so heads 0,1 produce large negative, heads 2,3 produce large positive.
        gate_tp.w_gate.weight[0:2, 0] = -20.0
        gate_tp.w_gate.weight[2:4, 0] = +20.0
    x_unit = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    attn_local = torch.full((1, 2 * 3), 2.0)
    y_tp = gate_tp(x_unit, attn_local)
    # Rank 1 selects heads 2..3 where sigmoid(+20) ~= 1.0 -> output ~= 2.0.
    torch.testing.assert_close(y_tp, torch.full((1, 6), 2.0), atol=1e-4, rtol=1e-4)


def test_cla_reuse_layer_mixin_init_and_branch_combination() -> None:
    class DummyCLALayer(CLAReuseLayerMixin, nn.Module):
        def __init__(self, layer_idx: int, config, cache_config):
            super().__init__()
            self.layer_idx = layer_idx
            self.hidden_size = 8
            self.num_heads = 2
            self.num_local_heads = 2
            self.kv_a_proj_with_mqa = nn.Linear(8, 8)
            self.kv_a_layernorm = nn.Identity()
            self.attn = SimpleNamespace(kv_sharing_target_layer_name=None)
            self._init_cla_reuse(
                config,
                prefix=f"model.layers.{layer_idx}.self_attn",
                cache_config=cache_config,
                disable_tp=True,
            )

    cfg = SimpleNamespace(
        num_hidden_layers=6,
        num_nextn_predict_layers=1,
        cla_explicit_mapping=[[0, 1, 2]],
        cla_swa_gate_window=512,
        index_topk=512,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        index_head_dim=128,
    )
    cache_cfg = SimpleNamespace(block_size=128, cache_dtype="mxfp4_ds_mla")

    layer1 = DummyCLALayer(1, cfg, cache_cfg)
    layer2 = DummyCLALayer(2, cfg, cache_cfg)

    assert layer1.cla_source_layer_idx == 0
    assert layer1.is_cla_fa_metadata_producer is True
    assert layer2.is_cla_fa_metadata_producer is False
    assert not hasattr(layer1, "kv_a_proj_with_mqa")
    assert not hasattr(layer1, "kv_a_layernorm")
    assert layer1.attn.kv_sharing_target_layer_name == "model.layers.0.self_attn.attn"
    assert layer1.cla_swa_attn_name == "model.cla_swa_layers.8.attn"
    assert layer1.cla_swa_page_size_padded == 128 * 656
    assert layer1.cla_metadata_key("decode") == ("cla_decode", 511)

    with torch.no_grad():
        layer1.swa_gate_global.w_gate.weight.zero_()
        layer1.swa_gate_local.w_gate.weight.zero_()
    x = torch.randn(2, 8)
    out = layer1.combine_cla_branches(x, torch.full((2, 6), 4.0), torch.full((2, 6), 2.0))
    # 0.5 * 4.0 + 0.5 * 2.0 == 3.0
    torch.testing.assert_close(out, torch.full((2, 6), 3.0))

    # Source layer (layer 0) cannot be initialized as a reuse layer.
    with pytest.raises(ValueError, match="not a CLA reuse layer"):
        DummyCLALayer(0, cfg, cache_cfg)


def test_sink_block_reservation_supports_new_and_legacy_sink_len() -> None:
    class FakeFreeQueue:
        def __init__(self, ids: list[int]):
            self.ids = list(ids)

        def popleft_n(self, n: int) -> list[int]:
            popped = self.ids[:n]
            self.ids = self.ids[n:]
            return popped

    # New vLLM params.sink_len style.
    mgr_new = SimpleNamespace(
        block_size=16,
        manager_config=SimpleNamespace(params=SimpleNamespace(sink_len=64)),
        block_pool=SimpleNamespace(free_block_queue=FakeFreeQueue([10, 11, 12, 13, 14, 15])),
    )
    reserved = reserve_sink_blocks(mgr_new, kv_cache_arg=SimpleNamespace())
    assert reserved == [10, 11, 12, 13]
    assert mgr_new.sink_blocks == [10, 11, 12, 13]
    assert mgr_new.block_pool.free_block_queue.ids == [14, 15]

    # Legacy kv_cache_spec.sink_len style.
    mgr_legacy = SimpleNamespace(
        block_size=32,
        manager_config=None,
        block_pool=SimpleNamespace(free_block_queue=FakeFreeQueue([1, 2, 3])),
    )
    reserved_legacy = reserve_sink_blocks(mgr_legacy, kv_cache_arg=SimpleNamespace(sink_len=64))
    assert reserved_legacy == [1, 2]
    assert mgr_legacy.sink_blocks == [1, 2]
    assert mgr_legacy.block_pool.free_block_queue.ids == [3]

    # Unaligned sink_len raises ValueError.
    mgr_bad = SimpleNamespace(
        block_size=32,
        manager_config=SimpleNamespace(params=SimpleNamespace(sink_len=48)),
        block_pool=SimpleNamespace(free_block_queue=FakeFreeQueue([1, 2])),
    )
    with pytest.raises(ValueError, match="positive block-aligned sink_len"):
        reserve_sink_blocks(mgr_bad, kv_cache_arg=SimpleNamespace())

    assert AscendSinkFullAttentionManager is not None
