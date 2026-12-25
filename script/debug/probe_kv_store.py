# SPDX-License-Identifier: Apache-2.0
"""Compare entire cache planes including unused slots on one verified NPU."""

import argparse
import statistics
import time

import torch
import torch_npu

from vllm_ascend.ops.openpangu_paged import _store, _store_pair


def measure(fn):
    for _ in range(8):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(40):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / 40)
    return round(statistics.median(samples), 2)


def measure_graph(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph, stream=stream):
            for _ in range(40):
                fn()
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        graph.replay()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / 40)
    return round(statistics.median(samples), 2)


def check(n, dtype, fragmented, blocks=52):
    ids = torch.arange(n)
    slots = (1 + (ids // 128 * 17 % 47)) * 128 + ids % 128 if fragmented else ids + 129
    if fragmented and n > 4:
        slots[-3:] = torch.tensor([49 * 128, 50 * 128, 51 * 128])
    assert slots.unique().numel() == n
    data = torch.randn(n, 576, dtype=torch.bfloat16)
    kv, kr = data.npu().split([512, 64], -1)
    idx = slots.to(dtype).npu()
    base = torch.full((52 * 128 * 704,), -13, dtype=torch.bfloat16)

    def planes(buf):
        return [
            t.view(52, 128, 1, w) for t, w in zip(buf.split([52 * 128 * d for d in (512, 64, 128)]), (512, 64, 128))
        ]

    if blocks > 52:
        # Use a production-sized allocation one implementation at a time.
        # The small cases above independently validate full memory contents.
        buf = torch.zeros(blocks * 128 * 704, device="npu", dtype=torch.bfloat16)
        a = b = c = [
            t.view(blocks, 128, 1, w)
            for t, w in zip(buf.split([blocks * 128 * d for d in (512, 64, 128)]), (512, 64, 128))
        ]
    ref = base.clone()
    for p, x in zip(planes(ref), data.split([512, 64], -1)):
        p.view(-1, x.size(1))[slots] = x
    bufs = [base.npu() for _ in range(3)]
    if blocks == 52:
        a, b, c = [planes(raw) for raw in bufs]

    def legacy():
        _store(a[0], idx, kv)
        _store(a[1], idx, kr)

    def original():
        for plane, rows in zip(b, (kv, kr)):
            rows = rows.contiguous().unsqueeze(1)
            torch_npu.npu_scatter_pa_kv_cache(rows, rows, plane, plane, idx, cache_mode="Norm")

    def paired():
        _store_pair(c[0], c[1], idx, kv, kr)

    if blocks > 52:
        for fn in (legacy, original, paired):
            for p in a:
                p[:52].fill_(-13)
            fn()
            for p, ref_plane in zip(a, planes(ref)):
                assert torch.equal(p[:52].cpu().view(torch.int16), ref_plane.view(torch.int16))
            print(blocks, n, fragmented, fn.__name__, "eager", measure(fn), "graph", measure_graph(fn), flush=True)
        return
    for raw, fn in zip(bufs, (legacy, original, paired)):
        fn()
        assert torch.equal(raw.cpu().view(torch.int16), ref.view(torch.int16)), (n, dtype, fragmented, fn.__name__)
    times = [measure(f) for f in (legacy, original, paired)] if dtype == torch.int32 and n >= 512 else []
    print(n, dtype, "fragmented" if fragmented else "contiguous", "bitwise OK", times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(20261225)
    print("times in us for legacy, original, paired")
    for dt in (torch.int32, torch.int64):
        for size in (1, 127, 128, 129, 303, 512, 2048, 4096):
            for fragmented in (False, True):
                check(size, dt, fragmented)
    if args.large:
        for size in (512, 2048, 4096):
            for fragmented in (False, True):
                check(size, torch.int32, fragmented, 16105)
