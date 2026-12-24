# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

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
