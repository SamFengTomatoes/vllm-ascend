# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Complete the 4-stream, 20-iteration normalization omitted by Mega mHC."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sinkhorn4(scores, mix):
    offsets = tl.program_id(0) * 16 + tl.arange(0, 16)
    x = tl.reshape(tl.load(scores + offsets), (4, 4))
    ex = tl.exp(x - tl.max(x, 1)[:, None])
    v = ex / tl.sum(ex, 1)[:, None] + 1.0e-6
    v = v / (tl.sum(v, 0)[None, :] + 1.0e-6)
    for _ in range(19):
        v = v / (tl.sum(v, 1)[:, None] + 1.0e-6)
        v = v / (tl.sum(v, 0)[None, :] + 1.0e-6)
    tl.store(mix + offsets, tl.reshape(v, (16,)))


def sinkhorn4(scores):
    if scores.dtype != torch.float32 or not scores.is_contiguous() or scores.shape[1:] != (4, 4):
        raise ValueError("expected contiguous FP32 [T,4,4]")
    out = torch.empty_like(scores)
    _sinkhorn4[(scores.shape[0],)](scores, out)
    return out
