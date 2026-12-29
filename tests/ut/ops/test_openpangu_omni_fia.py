# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the optional SWA512 decode path. No vendor extensions required."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

OPS = Path(__file__).resolve().parents[3] / "vllm_ascend" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def runtime(monkeypatch):
    registered = []
    monkeypatch.setitem(sys.modules, "torch_npu", NS())
    monkeypatch.setitem(sys.modules, "vllm.logger", NS(logger=Mock()))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.openpangu_v2", NS(_rotate=None))
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.openpangu_v2",
        NS(OpenPanguPagedMLA=type("MLA", (), {"register_oot": staticmethod(registered.append)})),
    )
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.openpangu_sink", NS(can_fuse_sink_merge=None, fused_sink_merge=None)
    )
    fia = _load("openpangu_omni_fia")
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.openpangu_omni_fia", fia)
    paged = _load("openpangu_paged")
    npu = NS(is_current_stream_capturing=Mock(return_value=False))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    return NS(fia=fia, paged=paged, npu=npu, registered=registered)


def _inputs():
    layer = torch.nn.Module()
    layer.window, layer.decode_width, layer.indexer = 512, 4, None
    layer.cfg = NS(qk_nope_head_dim=128, qk_rope_head_dim=64)
    layer.kv_cache = (torch.zeros(10, 128, 1, 512).bfloat16(), torch.zeros(10, 128, 1, 64).bfloat16(), None)
    layer._flash_wk = torch.zeros(12, 128, 512).bfloat16()
    layer._flash_wv = torch.randn(12, 128, 512).bfloat16().float()
    layer._flash_sink = torch.randn(128, 512).bfloat16().float()
    layer._flash_pe = torch.randn(128, 64).bfloat16().float()
    table = torch.zeros(8, 1024, dtype=torch.int32)
    table[:, 0] = torch.arange(1, 9)
    meta = NS(block_tables=table, slot_mapping=torch.arange(128, 160))
    qr = torch.zeros(32, 12, 128).bfloat16()[..., ::2]
    args = [
        meta,
        torch.zeros(32, 1).bfloat16(),
        torch.arange(32),
        None,
        torch.zeros(32, 12, 128).bfloat16(),
        qr,
        torch.ones(32, 512).bfloat16(),
        torch.ones(32, 64).bfloat16(),
        None,
        True,
    ]
    return layer, args


def test_real_dispatch_reorder_cross_page_rollback_and_padding(runtime, monkeypatch):
    paged = runtime.paged
    layer, args = _inputs()
    mask, metadata, attention, project = torch.empty(0), Mock(), Mock(), Mock()
    out = torch.randn(32, 12, 512).bfloat16()
    attention.return_value = (out, None)
    project.return_value = torch.randn(32, 12, 128).bfloat16()
    fia = runtime.fia._OmniFIA(mask, metadata, attention, project)
    monkeypatch.setattr(paged, "_swa_indices", Mock(side_effect=AssertionError("redundant indices")))
    paged.torch_npu.npu_scatter_nd_update_ = lambda t, i, v: t.index_copy_(0, i.flatten(), v)
    before = set(layer.state_dict())
    pointers = None
    meta, positions = args[0], args[2]
    for seq in ([127, 129, 4, 511, 512, 513, 8192, 8193], [8193, 127, 124, 130, 511, 512, 0, 0], [4] * 8):
        lens = torch.tensor(seq)
        positions.copy_((lens[:, None] - 4 + torch.arange(4)).flatten().clamp_min(0))
        meta.block_tables[:, 0] = torch.where(lens == 0, 0, torch.arange(8, 0, -1))
        meta.slot_mapping.copy_(torch.where(lens.repeat_interleave(4) == 0, -1, torch.arange(128, 160)))
        result = paged.paged_mla(layer, *args, omni_fia=fia)
        assert result.shape == (32, 1536) and torch.equal(result, project.return_value.flatten(1))
        assert layer.kv_cache[0][1, 0].eq(1).all()
        assert metadata.call_args.args == (12, 1, 512, 512)
        kw = metadata.call_args.kwargs
        assert kw["actual_seq_lengths"].dtype == kw["actual_seq_lengths_kv"].dtype == torch.int64
        assert kw["actual_seq_lengths"].equal(torch.arange(4, 33, 4))
        assert kw["actual_seq_lengths_kv"].equal(lens.clamp_min(4))
        assert (kw["aic_core_num"], kw["aiv_core_num"], kw["input_layout_kv"]) == (20, 40, "BnBsH")
        _, k, v = attention.call_args.args
        params = attention.call_args.kwargs
        assert k is v and k.data_ptr() == layer.kv_cache[0].data_ptr()
        assert params["key_rope"].data_ptr() == layer.kv_cache[1].data_ptr()
        assert params["meta_data"] is metadata.return_value and params["block_table"] is meta.block_tables
        assert params["actual_seq_kvlen"] is kw["actual_seq_lengths_kv"]
        assert params["query_rope"].is_contiguous() and params["atten_mask"] is mask
        assert params["key_sink"] is params["value_sink"]
        assert params["key_sink"][:, 0].float().equal(layer._flash_sink)
        assert params["key_rope_sink"][:, 0].float().equal(layer._flash_pe)
        for layout in (kw, params):
            assert layout["input_layout"] == "TND" and layout["sparse_mode"] == 4
            assert (layout["block_size"], layout["pre_tokens"], layout["next_tokens"]) == (128, 511, 0)
        assert project.call_args.args[0] is out
        assert project.call_args.args[1].float().equal(layer._flash_wv.transpose(1, 2))
        ptrs = [t.data_ptr() for t in (layer._omni_vt, layer._omni_ks, layer._omni_rs)]
        if pointers is not None:
            assert ptrs == pointers
        pointers = ptrs
    assert metadata.call_count == attention.call_count == project.call_count == 3
    assert set(layer.state_dict()) == before


def test_unsupported_and_disabled_use_sfa(runtime, monkeypatch):
    layer, args = _inputs()
    paged = runtime.paged
    paged._store = Mock()
    paged.sink_projection = Mock(return_value="base")
    sfa = Mock(return_value=(None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", sfa, raising=False)
    fail = Mock(side_effect=AssertionError("unexpected Omni dispatch"))
    fia = runtime.fia._OmniFIA(torch.empty(0), fail, fail, fail)
    assert paged.paged_mla(layer, *args) == "base"
    ref = sfa.call_args.kwargs["sparse_indices"]
    with monkeypatch.context() as m:
        m.setattr(args[0], "block_tables", torch.empty(8, 2048, dtype=torch.int32)[:, ::2])
        assert paged.paged_mla(layer, *args, omni_fia=fia) == "base"
        assert ref.equal(sfa.call_args.kwargs["sparse_indices"])
    for field, value in (("window", 2048), ("decode_width", 1), ("_flash_pe", torch.zeros(127, 64))):
        with monkeypatch.context() as m:
            m.setattr(layer, field, value)
            assert paged.paged_mla(layer, *args, omni_fia=fia) == "base"
    args[-1] = False
    layer.paged_mla = NS(paired_store=False)
    args[0].query_start_loc = torch.arange(0, 33, 4)
    args[0].seq_lens_gpu = torch.arange(4, 33, 4)
    assert paged.paged_mla(layer, *args, omni_fia=fail) == "base"
    assert sfa.call_count == 6


def test_extension_absent(runtime, monkeypatch):
    runtime.npu.get_device_name = lambda device: "Ascend910B4"
    runtime.npu.get_device_properties = lambda device: NS(cube_core_num=20, vector_core_num=40)
    monkeypatch.setitem(sys.modules, "omni_custom_ops", None)
    device = Mock(type="npu")
    assert runtime.fia.load_omni_fia(device) is None
    runtime.fia.logger.warning.assert_called_once()


def test_registration_warmup_and_cold_capture(runtime):
    layer, args = _inputs()
    loader = runtime.fia.load_omni_fia = Mock()
    forward = runtime.paged.paged_mla = Mock()
    runtime.paged.register_paged_mla()
    runtime.registered[-1]().forward(layer, *args)
    assert forward.call_args.kwargs["omni_fia"] is None
    runtime.paged.register_paged_mla(omni_fia=True)
    op = runtime.registered[-1]()
    runtime.npu.is_current_stream_capturing.return_value = True
    op.forward(layer, *args)
    assert forward.call_args.kwargs["omni_fia"] is None
    loader.assert_not_called()
    runtime.npu.is_current_stream_capturing.return_value = False
    op.forward(layer, *args)
    runtime.npu.is_current_stream_capturing.return_value = True
    op.forward(layer, *args)
    loader.assert_called_once()
    loader.return_value.prepare_weights.assert_called_once()
    assert forward.call_args.kwargs["omni_fia"] is loader.return_value


def test_dsa_keeps_indexer_and_does_not_call_fia(runtime, monkeypatch):
    layer, args = _inputs()
    layer.window = None
    layer.cfg.rope_interleave = False
    layer.indexer = NS(
        heads=1,
        dim=128,
        topk=2048,
        k_norm=lambda x: x,
        wk=lambda x: torch.empty(32, 128),
        wq_b=lambda q: torch.empty(32, 128),
        weights_proj=lambda x: torch.empty(32, 1),
    )
    sys.modules["vllm.model_executor.layers.openpangu_v2"]._rotate = lambda x, *_: x
    paged = runtime.paged
    paged._store = Mock()
    indices = torch.empty(32, 1, layer.indexer.topk, dtype=torch.int32)
    paged.torch_npu.npu_lightning_indexer = Mock(return_value=(indices, None))
    paged.sink_projection = Mock(return_value="dsa")
    sfa = Mock(return_value=(None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", sfa, raising=False)
    assert paged.paged_mla(layer, *args, omni_fia=Mock(side_effect=AssertionError("unexpected FIA"))) == "dsa"
    assert sfa.call_args.kwargs["sparse_indices"] is indices
    assert paged._store.call_count == 3


def test_full_registration_switches_only_graph(runtime, monkeypatch):
    layer, args = _inputs()
    layer.paged_mla = NS(paired_store=False)
    meta = args[0]
    meta.query_start_loc = torch.arange(0, 33, 4)
    meta.seq_lens_gpu = torch.arange(4, 33, 4)
    runtime.paged._store = Mock()
    runtime.paged.sink_projection = Mock(return_value="fallback")
    sfa = Mock(return_value=(None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", sfa, raising=False)
    metadata = Mock()
    attention = Mock(return_value=(torch.zeros(32, 12, 512).bfloat16(), None))
    projection = Mock(return_value=torch.zeros(32, 12, 128).bfloat16())
    fia = runtime.fia._OmniFIA(torch.empty(0), metadata, attention, projection)
    runtime.fia.load_omni_fia = Mock(return_value=fia)
    runtime.paged.register_paged_mla(omni_fia=True)
    op = runtime.registered[-1]()
    args[-1] = False
    assert op.forward(layer, *args) == "fallback"
    attention.assert_not_called()
    vt_ptr = layer._omni_vt.data_ptr()
    args[-1] = True
    runtime.npu.is_current_stream_capturing.return_value = True
    assert op.forward(layer, *args).shape == (32, 1536)
    assert vt_ptr == layer._omni_vt.data_ptr()
    attention.assert_called_once()
    sfa.assert_called_once()


def test_forward_local_tiling_through_registered_backend(runtime):
    runtime.paged._store = Mock()
    metadata = Mock(side_effect=lambda *a, **kw: kw["actual_seq_lengths_kv"].clone())
    attention = Mock(return_value=(torch.zeros(32, 12, 512).bfloat16(), None))
    projection = Mock(return_value=torch.zeros(32, 12, 128).bfloat16())
    fia = runtime.fia._OmniFIA(torch.empty(0), metadata, attention, projection)
    runtime.fia.load_omni_fia = Mock(return_value=fia)
    runtime.paged.register_paged_mla(omni_fia=True)
    layers = [_inputs(), _inputs()]
    for layer, _ in layers:
        layer.paged_mla = runtime.registered[-1]()
        assert layer.paged_mla.supports_fia_tiling

    def run(cache):
        for layer, args in layers:
            layer.paged_mla.forward(layer, *args, fia_tiling=cache)
            kw = attention.call_args.kwargs
            assert kw["block_table"] is args[0].block_tables
            assert kw["meta_data"].equal(kw["actual_seq_kvlen"])

    run(None)
    assert metadata.call_count == 2
    shared = {}
    run(shared)
    assert metadata.call_count == 3
    assert attention.call_args_list[-2].kwargs["meta_data"] is attention.call_args.kwargs["meta_data"]
    # An entry from another stream cannot be consumed, even for identical shapes.
    shared[fia] = (object(), None)
    run(shared)
    assert metadata.call_count == 4
    for _, args in layers:
        args[2].add_(128)
        args[2][-4:] = 0
    run({})
    assert metadata.call_count == 5 and attention.call_count == projection.call_count == 8
    assert attention.call_args.kwargs["meta_data"].tolist() == [132, 136, 140, 144, 148, 152, 156, 4]
