"""Compare split FP32 RoPE with torch_npu on Flash Q, K and indexer inputs."""

from functools import partial

import torch
import torch_npu
from bench_ring import measure
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import _rotate


def old(pos, xs):
    freq = 6400000.0 ** (-torch.arange(0, 64, 2, device=pos.device).float() / 64)
    phase = pos[:, None, None].float() * freq
    return [_rotate(x, phase, False) for x in xs]


def fused(pos, xs, cache):
    cos, sin = cache.index_select(0, pos).view(len(pos), 1, 2, 64).unbind(2)
    cos, sin = cos.contiguous().unsqueeze(0), sin.contiguous().unsqueeze(0)
    return [
        torch_npu.npu_rotary_mul(x.float().unsqueeze(0), cos, sin, rotary_mode="half").squeeze(0).to(x.dtype)
        for x in xs
    ]


def main():
    torch.npu.set_device(verified_devices()[0])
    torch.manual_seed(20261224)
    print("jit", getattr(torch.npu, "is_jit_compile_false", lambda: None)(), flush=True)
    freq = 6400000.0 ** (-torch.arange(0, 64, 2, device="npu").float() / 64)
    phase = torch.arange(131072, device="npu")[:, None].float() * freq
    c, s = phase.cos(), phase.sin()
    cache = torch.cat((c, c, s, s), -1)
    for t in (1, 4, 8, 32, 2048):
        pos = (torch.arange(t, device="npu") * 7919 + 131071) % 131072
        xs = [
            torch.randn(t, n, d, device="npu", dtype=torch.bfloat16)[..., start : start + 64]
            for n, d, start in [
                (12, 192, 128),
                (1, 576, 512),
                (1, 128, 0),
                (24, 128, 0),
            ]
        ]
        ref = old(pos, xs)
        got = fused(pos, xs, cache)
        neq = [int((a != b).sum().item()) for a, b in zip(ref, got, strict=True)]
        print(t, "mismatches", neq, flush=True)
        if t in (8, 32, 2048):
            for count in (2, 4):
                parts = xs[:count]
                print(
                    t,
                    count,
                    "reference/fused us",
                    measure(partial(old, pos, parts)),
                    measure(partial(fused, pos, parts, cache)),
                    flush=True,
                )


if __name__ == "__main__":
    main()
