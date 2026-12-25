# -*- coding: utf-8 -*-
"""Card-0 check: npu_scatter_pa_kv_cache vs npu_scatter_nd_update_ for all three KV plane widths."""
import time

import torch
import torch_npu

torch.npu.set_device(0)
DEV = "npu:0"
BLOCKS, PAGE = 16105, 128


def graph_time(fn, reps=100):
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


def current(cache, value_cache, slots, rows):
    torch_npu.npu_scatter_nd_update_(cache.view(-1, cache.shape[-1]), slots.reshape(-1, 1), rows.contiguous())


def candidate(cache, value_cache, slots, rows):
    width = cache.shape[-1]
    torch_npu.npu_scatter_pa_kv_cache(rows.view(-1, 1, width), rows.view(-1, 1, width), cache, value_cache, slots, cache_mode="Norm")


torch.manual_seed(0)
print(f"{'plane width':12s} {'rows':>18s} {'current us':>11s} {'candidate us':>13s} {'speedup':>8s}  same")
for width in (512, 64, 128):
    plane = torch.zeros(BLOCKS, PAGE, 1, width, dtype=torch.bfloat16, device=DEV)
    value_plane = torch.zeros_like(plane)
    for label, slots_cpu in (("decode 32 scattered", torch.randperm(BLOCKS * PAGE - 64)[:32]), ("prefill 2048 contiguous", torch.arange(4096, 4096 + 2048))):
        slots = slots_cpu.to(torch.int32).npu()
        rows = torch.randn(slots_cpu.numel(), width, dtype=torch.bfloat16, device=DEV)
        ref_plane, got_plane = plane.clone(), plane.clone()
        current(ref_plane, value_plane, slots, rows)
        try:
            candidate(got_plane, value_plane, slots, rows)
            torch.npu.synchronize()
            idx = slots_cpu.long()
            same = torch.equal(ref_plane.view(-1, width)[idx].cpu(), got_plane.view(-1, width)[idx].cpu())
            a = graph_time(lambda: current(plane, value_plane, slots, rows))
            b = graph_time(lambda: candidate(plane, value_plane, slots, rows))
            print(f"{width:<12d} {label:>18s} {a:11.1f} {b:13.1f} {a / b:7.1f}x  {same}")
        except Exception as e:  # noqa: BLE001
            print(f"{width:<12d} {label:>18s} candidate FAILED {type(e).__name__}: {str(e)[:160]}")
    del plane, value_plane, ref_plane, got_plane
    torch.npu.empty_cache()
