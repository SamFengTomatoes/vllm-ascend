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
    q = data(8, heads, 128)
    k = data(8192 // bs, bs, 1, 128)
    w = data(8, heads)
    table = torch.arange(8192 // bs, dtype=torch.int32, device=device).view(2, -1)
    lens = ints([17, 2700])
    qlen = ints([4, 8])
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
    got = top.cpu().view(8, -1)
    print("LI", bs, heads, top.shape, got[0, :20], got[1].max(), flush=True)
    for i in range(8):
        row = got[i]
        length = (17 if i < 4 else 2700) - 3 + i % 4
        used = min(2048, length)
        assert row[:used].unique().numel() == used
        assert row[:used].min() >= 0 and row[:used].max() < length
        assert row[used:].eq(-1).all()
    return top, qlen, lens, table


def sfa(bs, h, top, qlen, lens, table):
    q = data(8, h, 512)
    qr = data(8, h, 64)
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
    for i in range(8):
        t = top.cpu()[i].flatten()
        ids = t[t >= 0] + (i // 4) * 4096
        latent = kv.cpu().float().view(-1, 512)[ids]
        rotary = kr.cpu().float().view(-1, 64)[ids]
        scores = (q.cpu().float()[i] @ latent.T + qr.cpu().float()[i] @ rotary.T) * 192**-0.5
        ref = scores.softmax(-1) @ latent
        error = (out.cpu().float()[i] - ref).norm() / ref.norm()
        assert error < 0.01, error
        ref_max = scores.max(-1).values
        ref_sum = (scores - ref_max[:, None]).exp().sum(-1)
        torch.testing.assert_close(m.cpu().view(8, h)[i], ref_max, rtol=0.002, atol=0.002)
        torch.testing.assert_close(s.cpu().view(8, h)[i], ref_sum, rtol=0.01, atol=0.01)
        print("errors", i, error.item(), flush=True)


args = probe(128, 24)
for n in (12, 24):
    sfa(128, n, *args)
print("ok")
