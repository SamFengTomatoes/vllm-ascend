# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_ascend.ops import openpangu_paged as paged
from vllm_ascend.ops.openpangu_paged import cache_planes, decode_conv, merge_sinks


def test_overlay():
    page = 128 * 704 * 2
    raw = torch.zeros(4 * page, dtype=torch.uint8)
    attn = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=352, dtype=torch.bfloat16)
    mamba = MambaSpec(
        block_size=128, shapes=((2, 1024), (2, 512), (2, 3072)), dtypes=(torch.bfloat16,) * 3, page_size_padded=page
    )
    planes = cache_planes(raw, attn, 4, 128)
    states = cache_planes(raw, mamba, 4, 128)
    for p in planes:
        p[2].fill_(8)
    for s in states:
        s[1].fill_(3)
    for p in planes:
        assert p[2].eq(8).all()
        p[3].fill_(4)
    for s in states:
        assert s[1].eq(3).all()


def test_decode_recycle_and_padding():
    base = torch.randn(6, 7, 16)
    state = base[:, 2:4]
    original = base.clone()
    x = torch.randn(4, 16)
    w = torch.randn(3, 16)
    y = decode_conv(x, w, state, torch.tensor([4, 2, 0, 0]), torch.tensor([1, 0, 0, 0]))
    expected = x[0] + (torch.cat([original[4, 2:4], x[:1]]) * w).sum(0)
    torch.testing.assert_close(y[0], expected)
    torch.testing.assert_close(y[1], x[1] + x[1] * w[2])
    assert state[2, 0].eq(0).all()
    assert state[4, 0].equal(original[4, 3])
    assert state[4, 1].equal(x[0])
    assert base[1].equal(original[1])
    assert state[0].eq(0).all()


def test_merge_sinks():
    torch.manual_seed(23)
    q = torch.randn(3, 12, 16)
    qr = torch.randn(3, 12, 4)
    k = torch.randn(29, 16)
    kr = torch.randn(29, 4)
    scores = (q @ k.T + qr @ kr.T) * 0.2
    real = scores[..., 5:]
    maximum = real.amax(-1)
    total = (real - maximum.unsqueeze(-1)).exp().sum(-1)
    out = real.softmax(-1) @ k[5:]
    result = merge_sinks(q, qr, k[:5], kr[:5], 0.2, out, maximum[None], total[None])
    torch.testing.assert_close(result, scores.softmax(-1) @ k)


def test_mtp3_rejection_reorder_and_reuse():
    from vllm_ascend.ops.openpangu_paged import verify_conv

    torch.manual_seed(13)
    base = torch.randn(8, 11, 16)
    untouched = base.clone()
    pages = base[:, 2:8]
    w = torch.randn(3, 16)
    accepted = {2: [], 5: []}
    for step in range(10):
        slots = [2, 5, 0, 0] if step % 2 else [5, 2, 0, 0]
        if step == 6:
            accepted[2] = []
        x = torch.randn(4, 4, 16)
        pos = torch.tensor([len(accepted.get(s, [])) for s in slots])[:, None] + torch.arange(4)
        y = verify_conv(x.flatten(0, 1), w, pages, None, torch.tensor(slots), pos.flatten()).view_as(x)
        for i, s in enumerate(slots[:2]):
            rows = [torch.zeros(16), torch.zeros(16), *accepted[s], *x[i]]
            expected = x[i] + torch.stack(
                [(torch.stack(rows[j : j + 3]) * w).sum(0) for j in range(len(rows) - 6, len(rows) - 2)]
            )
            torch.testing.assert_close(y[i], expected)
            accepted[s].extend(x[i, : 1 + (step + i) % 4])
    assert pages[0].eq(0).all()
    assert base[3].equal(untouched[3])
    assert base[:, :2].equal(untouched[:, :2])
    assert base[:, 8:].equal(untouched[:, 8:])


def test_fused_mtp_page_writes():
    import pytest

    if not torch.npu.is_available():
        pytest.skip("requires an Ascend device")

    from vllm_ascend.ops.openpangu_paged import verify_conv
    from vllm_ascend.ops.triton.openpangu_mome import verify_window

    torch.manual_seed(17)
    channels = 512
    pages = torch.randn(7, 65536, dtype=torch.bfloat16, device="npu")
    original = pages.clone()
    actual = pages[:, 2048 : 2048 + 6 * channels].view(7, 6, channels)
    expected = actual.cpu()
    weight = torch.randn(3, channels, dtype=pages.dtype)
    w = weight.npu()
    for i in range(5):
        x = torch.randn(8, channels, dtype=pages.dtype)
        slots = torch.tensor([3, 5] if i % 2 else [5, 3], dtype=torch.int32)
        positions = (torch.tensor([i * (i + 1) // 2, 0])[:, None] + torch.arange(4)).flatten()
        y = verify_window(x.npu(), w, actual, slots.npu(), positions.npu())
        ref = verify_conv(x, weight, expected, None, slots, positions)
        torch.testing.assert_close(y.cpu(), ref, atol=0.04, rtol=0.02)
        assert torch.equal(actual.cpu(), expected), f"page mismatch at iteration {i}"
    assert pages[:, :2048].equal(original[:, :2048])
    assert pages[:, 2048 + 6 * channels :].equal(original[:, 2048 + 6 * channels :])


def test_mhc_backend_includes_post(monkeypatch):
    from types import SimpleNamespace

    from vllm.model_executor.models.openpangu_v2 import OpenPanguBlockMHC, OpenPanguSlotConv

    from vllm_ascend.ops.openpangu_mome import register_openpangu_mome

    registered = {}

    def capture(cls):
        registered[cls.__name__] = cls
        return cls

    monkeypatch.setattr(OpenPanguBlockMHC, "register_oot", capture)
    monkeypatch.setattr(OpenPanguSlotConv, "register_oot", capture)
    register_openpangu_mome(fuse_mhc=True)
    cls = registered["AscendOpenPanguBlockMHC"]
    assert "expand" in vars(cls)
    streams = torch.randn(4, 1, 16, dtype=torch.bfloat16).expand(-1, 4, -1)
    output = torch.randn(4, 16, dtype=torch.bfloat16)
    post = torch.randn(4, 4)
    mix = torch.randn(4, 4, 4)

    def op(y, x, p, m):
        assert x.is_contiguous()
        return OpenPanguBlockMHC.expand(x, y, p, m)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", op, raising=False)
    got = cls.expand(SimpleNamespace(streams=4), streams, output, post, mix)
    torch.testing.assert_close(got, OpenPanguBlockMHC.expand(streams, output, post, mix))


@torch.inference_mode()
def test_cached_mla_weights():
    from types import SimpleNamespace

    from vllm_ascend.ops.openpangu_paged import _inference_weights

    layer = torch.nn.Module()
    layer.cfg = SimpleNamespace(qk_nope_head_dim=4, v_head_dim=2, kv_lora_rank=8)
    layer.n = 3
    layer.kv_b_proj = torch.nn.Linear(8, 18, bias=False).bfloat16()
    layer.kv_a_layernorm = torch.nn.RMSNorm(8).bfloat16()
    layer.param_sink_compressed_kv = torch.randn(4, 8).bfloat16()
    layer.param_sink_k_pe = torch.randn(4, 2).bfloat16()
    before = set(layer.state_dict())
    weights = _inference_weights(layer)
    wk, wv, sink, pe = weights
    assert wk.is_contiguous() and wv.is_contiguous()
    assert wv.dtype == sink.dtype == pe.dtype == torch.float32
    assert torch.equal(torch.cat([wk, wv.bfloat16()], dim=1).view(18, 8), layer.kv_b_proj.weight)
    assert torch.equal(sink, layer.kv_a_layernorm(layer.param_sink_compressed_kv).float())
    assert torch.equal(pe, layer.param_sink_k_pe.float())
    assert all(x is y for x, y in zip(weights, _inference_weights(layer)))
    assert set(layer.state_dict()) == before


def test_cached_rotary_reorder_rollback_and_limit(monkeypatch):
    from vllm.model_executor.layers.openpangu_v2 import _rotate

    from vllm_ascend.ops import openpangu_paged as ops

    def rotary(x, cos, sin, rotary_mode):
        assert x.dtype == cos.dtype == sin.dtype == torch.float32
        assert rotary_mode == "half"
        assert cos.shape == sin.shape == (1, x.shape[1], 1, 64)
        assert cos.is_contiguous() and sin.is_contiguous()
        a, b = x.chunk(2, -1)
        return x * cos + torch.cat((-b, a), -1) * sin

    monkeypatch.setattr(ops.torch_npu, "npu_rotary_mul", rotary)
    table = ops._rotary_table(torch.device("cpu"), 6400000, 64, 256)
    assert table is ops._rotary_table(torch.device("cpu"), 6400000, 64, 256)
    for p in ([0], [0, 255, 256, 258], [254, 0, 1, 254]):
        positions = torch.tensor(p)
        rows = ops._rotary_rows(table, positions)
        phase = positions[:, None, None].float() * (6400000 ** (-torch.arange(0, 64, 2).float() / 64))
        for heads in (1, 12, 24):
            x = torch.randn(len(p), heads, 128).bfloat16()[..., :64]
            expected = _rotate(x, phase, False)
            assert torch.equal(ops._rotate_cached(x, rows, False), expected)


def test_batch_decode_rope(monkeypatch):
    positions = torch.empty(33, dtype=torch.long)[1:]
    states = list(torch.ones((17, 8), dtype=torch.int32).unbind())
    table = torch.arange(8300 * 128, dtype=torch.float32).view(-1, 128)
    rows = paged._rotary_rows
    calls = []

    def record(table, pos):
        calls.append(pos.clone())
        return rows(table, pos)

    monkeypatch.setattr(paged, "_rotary_rows", record)
    for n, start in ((8, 126), (5, 128), (7, 8191), (8, 8189)):
        positions.copy_(torch.arange(32) + start)
        positions[4 * n :] = -9
        for i, state in enumerate(states):
            state.fill_(1)
            state[n:] = 0
            state[i % n] = -1 if i % 2 else 0
        calls.clear()
        output = paged._batch_decode_rope(table, positions, states)
        assert len(calls) == 1 and calls[0].shape == (17 * 32,)
        for i, (state, (pos, flags, ((cos, sin), rotate))) in enumerate(zip(states, output, strict=True)):
            ref = torch.where(state[:, None] > 0, positions.view(8, 4), 0).flatten()
            assert rotate is paged._rotate_cached
            expected = (ref, (ref[::4] > 0).int(), *rows(table, ref))
            for got, want in zip((pos, flags, cos, sin), expected, strict=True):
                assert got.storage_offset() == i * got.numel()
                assert got.stride() == want.stride()
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        states.reverse()
