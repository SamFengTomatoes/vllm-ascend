# -*- coding: utf-8 -*-
"""Standalone NPU check: fused sink merge against the reference implementation.

Loads the kernel from a file path so the project source tree is not modified.
"""
import importlib.util
import sys
import time

import torch
import torch_npu

torch.npu.set_device(0)
DEV = "npu:0"
spec = importlib.util.spec_from_file_location("openpangu_sink", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def reference_fp32(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total, wv):
    # Verbatim from vllm_ascend/ops/openpangu_paged.py (merge_sinks + caller),
    # stopping before the BF16 cast.
    scores = (
        query.float() @ latent_sink.float().T + rotary.float() @ rotary_sink.float().T
    ) * scale
    maximum = maximum.reshape(*scores.shape[:2], 1).float()
    total = total.reshape_as(maximum).float()
    shift = torch.maximum(maximum, scores.amax(-1, keepdim=True))
    mass = total * (maximum - shift).exp()
    weights = (scores - shift).exp()
    context = (mass * result.float() + weights @ latent_sink.float()) / (
        mass + weights.sum(-1, keepdim=True)
    )
    return torch.bmm(context.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1).flatten(1)


def reference(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total, wv):
    return reference_fp32(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total, wv).to(torch.bfloat16)


def graph_time(fn, reps=50):
    """Device time per call: replay `reps` launches captured in one NPU graph."""
    s = torch.npu.Stream()
    with torch.npu.stream(s):
        for _ in range(3):
            fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(reps):
            fn()
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e6 / (5 * reps)


torch.manual_seed(0)
for tokens, heads, lse_shape in [
    (32, 12, (32, 12, 1)),
    (32, 12, (32, 12)),
    (39, 12, (39, 12, 1)),
    (4, 12, (4, 12, 1)),
    (20, 12, (20, 12, 1)),
    (68, 12, (68, 12, 1)),
    (1, 12, (1, 12, 1)),
    (32, 48, (32, 48, 1)),
]:
    q = torch.randn(tokens, heads, 512, device=DEV).to(torch.bfloat16)
    r = torch.randn(tokens, heads, 64, device=DEV).to(torch.bfloat16)
    sink = torch.randn(128, 512, device=DEV)
    pe = torch.randn(128, 64, device=DEV)
    res = torch.randn(tokens, heads, 512, device=DEV).to(torch.bfloat16)
    maximum = -torch.rand(lse_shape, device=DEV) * 20
    total = torch.rand(lse_shape, device=DEV) * 5000
    wv = torch.randn(heads, 128, 512, device=DEV)
    scale = (128 + 64) ** -0.5
    ref32 = reference_fp32(q, r, sink, pe, scale, res, maximum, total, wv)
    ref = ref32.to(torch.bfloat16)
    got = mod.fused_sink_merge(q, r, sink, pe, scale, res, maximum, total, wv).float()
    # (a) FP32 level: fused (BF16 output) against the unrounded reference.
    rel32 = ((got - ref32).abs() / ref32.abs().clamp_min(1e-3)).max().item()
    # (b) BF16 level: how often does it differ from rounding the reference.
    same = (got == ref.float()).float().mean().item()
    off_by_one = ((got != ref.float()) & ((got - ref32).abs() <= ref32.abs() * (2**-7 + 1e-6))).float().mean().item()
    print(
        f"T={tokens:3d} H={heads:2d} lse={str(lse_shape):12s} identical={same * 100:6.2f}%  "
        f"within_one_bf16_step={off_by_one * 100:6.2f}%  max_rel_vs_fp32={rel32:.2e}  "
        f"nan={bool(torch.isnan(got).any())}"
    )
    if heads == 12:
        t_ref = graph_time(lambda: reference(q, r, sink, pe, scale, res, maximum, total, wv))
        t_fused = graph_time(lambda: mod.fused_sink_merge(q, r, sink, pe, scale, res, maximum, total, wv))
        print(f"    device time per call (NPU graph): reference {t_ref:7.1f} us   fused {t_fused:7.1f} us   speedup {t_ref / t_fused:.2f}x")

print("\n== larger token counts (where does the fused path stop winning?)")
for tokens in (128, 256, 512):
    heads = 12
    q = torch.randn(tokens, heads, 512, device=DEV).to(torch.bfloat16)
    r = torch.randn(tokens, heads, 64, device=DEV).to(torch.bfloat16)
    sink = torch.randn(128, 512, device=DEV)
    pe = torch.randn(128, 64, device=DEV)
    res = torch.randn(tokens, heads, 512, device=DEV).to(torch.bfloat16)
    maximum = -torch.rand(tokens, heads, 1, device=DEV) * 20
    total = torch.rand(tokens, heads, 1, device=DEV) * 5000
    wv = torch.randn(heads, 128, 512, device=DEV)
    scale = (128 + 64) ** -0.5
    t_ref = graph_time(lambda: reference(q, r, sink, pe, scale, res, maximum, total, wv), reps=20)
    t_fused = graph_time(lambda: mod.fused_sink_merge(q, r, sink, pe, scale, res, maximum, total, wv), reps=20)
    print(f"  T={tokens:4d}: reference {t_ref:8.1f} us   fused {t_fused:8.1f} us   speedup {t_ref / t_fused:.2f}x")

print("\n== real outputs of npu_sparse_flash_attention: shape / dtype / contiguity, and fused vs reference on them")
try:
    import vllm_ascend  # noqa: F401  (registers the _C_ascend custom ops)

    blocks, page = 16, 128
    tokens = 32
    latent = torch.randn(blocks, page, 1, 512, device=DEV).to(torch.bfloat16)
    rope = torch.randn(blocks, page, 1, 64, device=DEV).to(torch.bfloat16)
    table = torch.arange(blocks, dtype=torch.int32, device=DEV).reshape(1, blocks).repeat(tokens, 1)
    lens = torch.full((tokens,), 512, dtype=torch.int32, device=DEV)
    ends = torch.arange(1, tokens + 1, dtype=torch.int32, device=DEV)
    idx = (torch.arange(512, device=DEV, dtype=torch.int32) + 0).unsqueeze(0).repeat(tokens, 1).unsqueeze(1)
    query = torch.randn(tokens, 12, 512, device=DEV).to(torch.bfloat16)
    qr = torch.randn(tokens, 12, 64, device=DEV).to(torch.bfloat16)
    out, maximum, total = torch.ops.npu.npu_sparse_flash_attention(
        query=query, key=latent, value=latent, sparse_indices=idx, scale_value=scale,
        sparse_block_size=1, block_table=table, actual_seq_lengths_query=ends,
        actual_seq_lengths_kv=lens, query_rope=qr, key_rope=rope, layout_query="TND",
        layout_kv="PA_BSND", sparse_mode=3, attention_mode=2, return_softmax_lse=True,
    )
    torch.npu.synchronize()
    for name, t in (("out", out), ("maximum", maximum), ("total", total)):
        print(f"  {name:8s} shape={tuple(t.shape)} dtype={t.dtype} contiguous={t.is_contiguous()} stride={t.stride()}")
    print("  out sample:", out.float().flatten()[:3].tolist(), " max sample:", maximum.flatten()[:3].tolist(), " total sample:", total.flatten()[:3].tolist())
except Exception as e:  # noqa: BLE001
    print("  sparse attention probe failed:", type(e).__name__, str(e)[:300])

print("allocated MB:", round(torch.npu.memory_allocated() / 1e6, 1))
