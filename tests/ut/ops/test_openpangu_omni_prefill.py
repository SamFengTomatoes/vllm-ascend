# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise eager prefill through the registered paged MLA backend on CPU."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from . import test_openpangu_omni_fia as decode

runtime = decode.runtime


def _chunk(chunks):
    start = [0]
    for _, size in chunks:
        start.append(start[-1] + size)
    lengths = [history + size for history, size in chunks]
    return NS(
        num_actual_tokens=start[-1],
        num_prefills=len(chunks),
        num_decodes=0,
        num_decode_tokens=0,
        causal=True,
        actual_seq_lengths_q=start[1:],
        seq_lens_list=lengths,
        query_start_loc=torch.tensor(start, dtype=torch.int32),
        seq_lens_gpu=torch.tensor(lengths, dtype=torch.int32),
        slot_mapping=torch.arange(128, 128 + start[-1]),
        block_tables=torch.ones(len(chunks), 1024, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "chunks, allowed",
    [
        ([(0, 4096)], True),
        ([(4096, 4096)], True),
        ([(0, 1024), (5120, 3072)], True),
        ([(0, 5), (123, 11), (0, 129), (0, 512), (507, 7), (4093, 9)], True),
        ([(0, 5)] * 8, True),
        ([(0, 5)] * 9, False),
        ([(0, 4097)], False),
        ([(4097, 4096)], False),
        ([(0, 4096), (0, 5)], False),
        ([(0, 4), (0, 32)], False),
        ([(0, 32), (0, 1)], False),
        ([(0, 32), (-1, 32)], False),
    ],
)
def test_supported_chunks(runtime, chunks, allowed):
    meta = _chunk(chunks)
    assert runtime.fia.supports_omni_prefill(meta, meta.num_actual_tokens) is allowed


@pytest.fixture
def path(runtime, monkeypatch):
    layer, args = decode._inputs()
    args[0] = _chunk([(0, 12), (120, 20)])
    args[2] = torch.cat([torch.arange(12), torch.arange(120, 140)])
    args[-1] = False
    meta = args[0]
    meta.block_tables[1, :2] = torch.tensor([2, 3])
    meta.slot_mapping[12:] = 2 * 128 + args[2][12:]
    paged = runtime.paged
    paged._store = Mock()
    paged._store_pair = Mock()
    paged.sink_projection = Mock(return_value="fallback")
    paged._swa_indices = Mock(wraps=paged._swa_indices)
    sfa = Mock(return_value=(None, None, None))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", sfa, raising=False)
    fia = runtime.fia._OmniFIA(
        torch.empty(0),
        Mock(side_effect=lambda *a, **kw: kw["actual_seq_lengths_kv"].clone()),
        Mock(return_value=(torch.zeros(32, 12, 512, dtype=torch.bfloat16), None)),
        Mock(return_value=torch.ones(32, 12, 128, dtype=torch.bfloat16)),
    )
    runtime.fia.load_omni_fia = Mock(return_value=fia)

    def register(**kwargs):
        paged.register_paged_mla(**kwargs)
        layer.paged_mla = runtime.registered[-1]()
        return layer.paged_mla

    register(store_mode="paired", omni_prefill_fia=True)
    return NS(
        layer=layer,
        args=args,
        meta=meta,
        paged=paged,
        fia=fia,
        sfa=sfa,
        register=register,
        run=lambda **kw: layer.paged_mla.forward(layer, *args, **kw),
    )


def test_ragged_prefill_uses_one_store_and_fresh_metadata(path):
    p, layer = path, path.layer
    assert not layer.paged_mla.supports_fia_tiling
    cache = {p.fia: (None, "decode-only")}
    assert p.run(fia_tiling=cache).shape == (32, 1536)
    p.paged._store_pair.assert_called_once()
    p.paged._store.assert_not_called()
    p.paged._swa_indices.assert_not_called()
    p.sfa.assert_not_called()
    kw = p.fia.metadata.call_args.kwargs
    assert kw["batch_size"] == 2
    assert kw["actual_seq_lengths"].tolist() == [12, 32]
    assert kw["actual_seq_lengths_kv"].tolist() == [12, 140]
    assert kw["actual_seq_lengths"].dtype == kw["actual_seq_lengths_kv"].dtype == torch.int64
    assert p.fia.attention.call_args.kwargs["block_table"] is p.meta.block_tables
    assert p.fia.attention.call_args.args[1].data_ptr() == layer.kv_cache[0].data_ptr()
    vt = layer._omni_vt
    p.meta.seq_lens_list[1] += 1
    p.meta.seq_lens_gpu[1] += 1
    p.args[2][12:] += 1
    p.meta.slot_mapping[12:] += 1
    p.run(fia_tiling=cache)
    assert p.fia.metadata.call_count == p.fia.attention.call_count == p.paged._store_pair.call_count == 2
    assert p.fia.attention.call_args.kwargs["meta_data"].tolist() == [12, 141]
    assert cache == {p.fia: (None, "decode-only")}
    assert layer._omni_vt is vt


@pytest.mark.parametrize(
    "field, value",
    [
        ("num_decodes", 1),
        ("num_decode_tokens", 4),
        ("causal", False),
        ("actual_seq_lengths_q", [4, 32]),
        ("actual_seq_lengths_q", [12, 31]),
        ("seq_lens_list", [12, 8193]),
        ("slot_mapping", torch.arange(33)),
        ("seq_lens_gpu", torch.ones(3, dtype=torch.int32)),
        ("block_tables", torch.ones(2, 512, dtype=torch.int32)),
    ],
)
def test_rejection_rebuilds_indices_without_second_store(path, field, value):
    setattr(path.meta, field, value)
    assert path.run() == "fallback"
    path.paged._store_pair.assert_called_once()
    path.paged._store.assert_not_called()
    path.fia.metadata.assert_not_called()
    path.paged._swa_indices.assert_called_once()
    path.sfa.assert_called_once()


def test_graph_and_capture_never_select_prefill(path, runtime):
    path.run()
    runtime.npu.is_current_stream_capturing.return_value = True
    assert path.run() == "fallback"
    path.args[-1] = True
    assert path.run() == "fallback"
    path.fia.attention.assert_called_once()
    assert path.sfa.call_count == 2


@pytest.mark.parametrize("switches", [{"store_mode": "paired"}, {"omni_prefill_fia": True}])
def test_default_or_legacy_does_not_load_extension(path, runtime, switches):
    path.register(**switches)
    assert path.run() == "fallback"
    runtime.fia.load_omni_fia.assert_not_called()


def test_extension_unavailable(path, runtime):
    runtime.fia.load_omni_fia.return_value = None
    assert path.run() == "fallback"
    path.paged._store_pair.assert_called_once()
    path.sfa.assert_called_once()
