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


def check(n, dtype, fragmented):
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

    ref = base.clone()
    for p, x in zip(planes(ref), data.split([512, 64], -1)):
        p.view(-1, x.size(1))[slots] = x
    bufs = [base.npu() for _ in range(3)]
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

    for raw, fn in zip(bufs, (legacy, original, paired)):
        fn()
        assert torch.equal(raw.cpu().view(torch.int16), ref.view(torch.int16)), (n, dtype, fragmented, fn.__name__)
    times = [measure(f) for f in (legacy, original, paired)] if dtype == torch.int32 and n >= 512 else []
    print(n, dtype, "fragmented" if fragmented else "contiguous", "bitwise OK", times, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    torch.npu.set_device(parser.parse_args().device)
    torch.manual_seed(20261225)
    print("times in us for legacy, original, paired")
    for dt in (torch.int32, torch.int64):
        for size in (1, 127, 128, 129, 303, 512, 2048, 4096):
            for fragmented in (False, True):
                check(size, dt, fragmented)
