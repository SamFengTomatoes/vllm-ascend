# -*- coding: utf-8 -*-
"""Card-0 check before integrating npu_scatter_pa_kv_cache: duplicate slots and smaller row counts."""
import time

import torch
import torch_npu

torch.npu.set_device(0)
DEV = "npu:0"
BLOCKS, PAGE, WIDTH = 4096, 128, 512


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


def current(cache, slots, rows):
    torch_npu.npu_scatter_nd_update_(cache.view(-1, WIDTH), slots.reshape(-1, 1), rows.contiguous())


def candidate(cache, slots, rows):
    rows = rows.view(-1, 1, WIDTH)
    torch_npu.npu_scatter_pa_kv_cache(rows, rows, cache, cache, slots, cache_mode="Norm")


print("== 1. duplicate slots (decode graph padding): rows 0-7 real, rows 8-31 padding pointing at slot 0")
plane = torch.zeros(BLOCKS, PAGE, 1, WIDTH, dtype=torch.bfloat16, device=DEV)
real = torch.tensor([5, 900, 77, 312, 40000, 65536, 123456, 7], dtype=torch.int32)
slots = torch.cat([real, torch.zeros(24, dtype=torch.int32)]).npu()
rows = torch.randn(32, WIDTH, dtype=torch.bfloat16, device=DEV)
ref, got = plane.clone(), plane.clone()
current(ref, slots, rows)
try:
    candidate(got, slots, rows)
    torch.npu.synchronize()
    same = torch.equal(ref.view(-1, WIDTH)[real.long()].cpu(), got.view(-1, WIDTH)[real.long()].cpu())
    print("   real rows identical:", same, "| nan in cache:", bool(torch.isnan(got.float()).any()))
except Exception as e:  # noqa: BLE001
    print("   candidate FAILED:", type(e).__name__, str(e)[:220])

print("\n== 2. contiguous writes of different sizes (prefill chunks)")
print(f"   {'rows':>6s} {'current us':>11s} {'candidate us':>13s} {'saved us':>9s}")
for n in (32, 128, 256, 512, 1024, 2048):
    slots = torch.arange(4096, 4096 + n, dtype=torch.int32, device=DEV)
    rows = torch.randn(n, WIDTH, dtype=torch.bfloat16, device=DEV)
    ref, got = plane.clone(), plane.clone()
    current(ref, slots, rows)
    candidate(got, slots, rows)
    torch.npu.synchronize()
    ok = torch.equal(ref.view(-1, WIDTH)[4096:4096 + n].cpu(), got.view(-1, WIDTH)[4096:4096 + n].cpu())
    a = graph_time(lambda: current(plane, slots, rows))
    b = graph_time(lambda: candidate(plane, slots, rows))
    print(f"   {n:6d} {a:11.1f} {b:13.1f} {a - b:9.1f}   identical={ok}")
