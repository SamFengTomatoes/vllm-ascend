"""Run on one verified 910B4 before selecting graph primitives."""

import torch
import torch_npu
from verify_devices import verified_devices

from vllm_ascend.utils import enable_custom_op

torch.npu.set_device(verified_devices()[0])
enable_custom_op()
torch.manual_seed(42)
device = "npu"


def data(*shape):
    return torch.randn(*shape, device=device, dtype=torch.bfloat16)


def ints(items):
    return torch.tensor(items, device=device, dtype=torch.int32)


def probe(bs, heads):
    q = data(2, heads, 128)
    k = data(8192 // bs, bs, 1, 128)
    w = data(2, heads)
    table = torch.arange(8192 // bs, dtype=torch.int32, device=device).view(2, -1)
    lens = ints([17, 2700])
    qlen = ints([1, 2])
    top, _ = torch_npu.npu_lightning_indexer(
        query=q,
        key=k,
        weights=w,
        actual_seq_lengths_query=qlen,
        actual_seq_lengths_key=lens,
        block_table=table,
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=2048,
        sparse_mode=3,
    )
    got = top.cpu().view(2, -1)
    print("LI", bs, heads, top.shape, got[0, :20], got[1].max(), flush=True)
    assert got[0, :17].sort().values.tolist() == list(range(17))
    assert got[0, 17:].eq(-1).all()
    assert got[1].max() < 2700
    return top, qlen, lens, table


def sfa(bs, h, top, qlen, lens, table):
    q = data(2, h, 512)
    qr = data(2, h, 64)
    kv = data(8192 // bs, bs, 1, 512)
    kr = data(8192 // bs, bs, 1, 64)
    out, m, s = torch.ops._C_ascend.npu_sparse_flash_attention(
        query=q,
        key=kv,
        value=kv,
        sparse_indices=top,
        scale_value=192**-0.5,
        sparse_block_size=1,
        block_table=table,
        actual_seq_lengths_query=qlen,
        actual_seq_lengths_kv=lens,
        query_rope=qr,
        key_rope=kr,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=True,
    )
    print(
        "SFA",
        bs,
        h,
        out.shape,
        m.shape,
        s.shape,
        out.cpu().isfinite().all().item(),
        flush=True,
    )
    for i in range(2):
        t = top.cpu()[i].flatten()
        ids = t[t >= 0] + i * 4096
        latent = kv.cpu().float().view(-1, 512)[ids]
        rotary = kr.cpu().float().view(-1, 64)[ids]
        scores = (q.cpu().float()[i] @ latent.T + qr.cpu().float()[i] @ rotary.T) * 192**-0.5
        ref = scores.softmax(-1) @ latent
        print(
            "errors",
            (out.cpu().float()[i] - ref).norm() / ref.norm(),
            m.cpu().flatten()[:4],
            scores.max(-1).values[:4],
            s.cpu().flatten()[:4],
            flush=True,
        )


for bs in [64, 128]:
    for heads in [24, 64]:
        try:
            args = probe(bs, heads)
        except (RuntimeError, AssertionError, TypeError) as e:
            print("FAIL LI", bs, heads, str(e)[:650])
            continue
        for n in [12, 24]:
            try:
                sfa(bs, n, *args)
            except (RuntimeError, AssertionError, TypeError) as e:
                print("FAIL SFA", bs, n, str(e)[:650])
        break
