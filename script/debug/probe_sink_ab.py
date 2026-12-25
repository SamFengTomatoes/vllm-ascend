# SPDX-License-Identifier: Apache-2.0
"""Time only the sink/projection tail on real SFA outputs with graph replay."""

import json
import statistics

import torch
import torch_npu
from verify_devices import verified_devices

from vllm_ascend.ops.openpangu_paged import sink_projection
from vllm_ascend.ops.triton.openpangu_sink import fused_sink_merge
from vllm_ascend.utils import enable_custom_op


def capture(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            fn()
        g = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(g, stream=stream):
            for _ in range(8):
                out = fn()
    torch.npu.current_stream().wait_stream(stream)
    g.replay()
    torch.npu.synchronize()
    return g, out


def elapsed(g):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(5):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 40


def probe(tokens, heads):
    bs = tokens // 4

    def rand(*dims):
        return torch.randn(*dims, device="npu").bfloat16()

    q, qr = rand(tokens, heads, 512), rand(tokens, heads, 64)
    latent, rope = rand(bs * 4, 128, 1, 512), rand(bs * 4, 128, 1, 64)
    table = torch.arange(bs * 4, device="npu", dtype=torch.int32).view(bs, 4)
    ends = torch.arange(4, tokens + 1, 4, dtype=torch.int32, device="npu")
    lens = torch.full((bs,), 512, device="npu", dtype=torch.int32)
    idx = torch.arange(512, dtype=torch.int32, device="npu")[None, :].repeat(tokens, 1)
    idx = torch.where(idx <= (508 + torch.arange(tokens, device="npu", dtype=torch.int32) % 4)[:, None], idx, -1)
    scale = 192**-0.5
    out, m, s = torch.ops._C_ascend.npu_sparse_flash_attention(
        query=q,
        key=latent,
        value=latent,
        sparse_indices=idx.unsqueeze(1),
        scale_value=scale,
        sparse_block_size=1,
        block_table=table,
        actual_seq_lengths_query=ends,
        actual_seq_lengths_kv=lens,
        query_rope=qr,
        key_rope=rope,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=True,
    )
    args = (
        q,
        qr,
        rand(128, 512).float(),
        rand(128, 64).float(),
        scale,
        out,
        m,
        s,
        rand(heads, 128, 512).float(),
        torch.bfloat16,
    )
    ref, expected = capture(lambda: sink_projection(*args))
    fused, actual = capture(lambda: fused_sink_merge(*args))
    a, b = actual.cpu().float(), expected.cpu().float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = (a - b).abs()
    fraction = (delta != 0).float().mean().item()
    timing = [[], []]
    for i in range(9):
        for j in (i % 2, 1 - i % 2):
            timing[j].append(elapsed((ref, fused)[j]))
    r, f = map(statistics.median, timing)
    print(
        json.dumps(
            dict(
                tokens=tokens,
                heads=heads,
                stats_shape=list(m.shape),
                different=fraction,
                norm_error=(delta.norm() / b.norm()).item(),
                max_abs=delta.max().item(),
                ref_us=r,
                fused_us=f,
                speedup=r / f,
                raw_us=timing,
            )
        ),
        flush=True,
    )
    assert fraction < 1e-3 and (delta <= b.abs() * 2**-6 + 1e-5).all()


if __name__ == "__main__":
    torch.npu.set_device(verified_devices()[0])
    enable_custom_op()
    torch.manual_seed(20261225)
    for h in (12, 24):
        for t in (4, 8, 16, 32):
            probe(t, h)
