# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused OpenPangu sink merge and value projection for small decode batches."""

import torch
from vllm.triton_utils import tl, triton

# Tokens per program. The kernels reload the shared sink table and the head's
# value projection for every program, so they only pay off for decode, where
# the whole batch is a few dozen rows.
TOKEN_TILE = 16
MAX_FUSED_TOKENS = 96


@triton.jit
def _sink_weights_kernel(
    Q,
    R,
    Sink,
    Pe,
    Max,
    Tot,
    Weights,
    Joint,
    scale,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    S: tl.constexpr,
    TT: tl.constexpr,
    KB: tl.constexpr,
):
    # Scores and the joint-softmax numerators of merge_sinks, per head and
    # token tile. The two products are FP32 tl.dot, which matches torch.matmul
    # in FP32; the rest follows merge_sinks exactly.
    pid = tl.program_id(0)
    head = pid % H
    token = (pid // H) * TT + tl.arange(0, TT)
    live = token < T
    row = token * H + head
    sink = tl.arange(0, S)
    scores = tl.zeros([S, TT], dtype=tl.float32)
    for i in tl.static_range(D // KB):
        k = i * KB + tl.arange(0, KB)
        q = tl.load(Q + row[None, :] * D + k[:, None], mask=live[None, :], other=0.0).to(tl.float32)
        scores += tl.dot(tl.load(Sink + sink[:, None] * D + k[None, :]), q)
    for i in tl.static_range(RD // KB):
        k = i * KB + tl.arange(0, KB)
        r = tl.load(R + row[None, :] * RD + k[:, None], mask=live[None, :], other=0.0).to(tl.float32)
        scores += tl.dot(tl.load(Pe + sink[:, None] * RD + k[None, :]), r)
    scores = tl.trans(scores) * scale
    maximum = tl.load(Max + row, mask=live, other=0.0)
    total = tl.load(Tot + row, mask=live, other=0.0)
    shift = tl.maximum(maximum, tl.max(scores, axis=1))
    mass = total * tl.exp(maximum - shift)
    weights = tl.exp(scores - shift[:, None])
    tl.store(Weights + row[:, None] * S + sink[None, :], weights, mask=live[:, None])
    tl.store(Joint + row * 2, mass, mask=live)
    tl.store(Joint + row * 2 + 1, mass + tl.sum(weights, axis=1), mask=live)


@triton.jit
def _sink_apply_kernel(
    Weights,
    Joint,
    Sink,
    Res,
    WV,
    Out,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    V: tl.constexpr,
    TT: tl.constexpr,
    DB: tl.constexpr,
):
    # (mass * result + weights @ sink) / denominator, then the head's value
    # projection, written straight into the [tokens, heads * V] output layout.
    pid = tl.program_id(0)
    head = pid % H
    token = (pid // H) * TT + tl.arange(0, TT)
    live = token < T
    row = token * H + head
    sink = tl.arange(0, S)
    weights = tl.load(Weights + row[:, None] * S + sink[None, :], mask=live[:, None], other=0.0)
    mass = tl.load(Joint + row * 2, mask=live, other=0.0)
    denom = tl.load(Joint + row * 2 + 1, mask=live, other=1.0)
    value = tl.zeros([TT, V], dtype=tl.float32)
    for i in tl.static_range(D // DB):
        d = i * DB + tl.arange(0, DB)
        merged = tl.dot(weights, tl.load(Sink + sink[:, None] * D + d[None, :]))
        res = tl.load(Res + row[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
        merged = (mass[:, None] * res.to(tl.float32) + merged) / denom[:, None]
        projection = tl.load(WV + head * V * D + tl.arange(0, V)[None, :] * D + d[:, None])
        value += tl.dot(merged, projection)
    tl.store(
        Out + token[:, None] * (H * V) + head * V + tl.arange(0, V)[None, :],
        value.to(Out.dtype.element_ty),
        mask=live[:, None],
    )


def _supported(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total, wv, out_dtype):
    if query.ndim != 3 or wv.ndim != 3 or latent_sink.ndim != 2 or rotary_sink.ndim != 2:
        return False
    heads, dim = query.shape[1], query.shape[2]
    return (
        query.ndim == rotary.ndim == result.ndim == 3
        and query.shape[0] == rotary.shape[0] == result.shape[0]
        and query.shape[1] == rotary.shape[1] == result.shape[1] == wv.shape[0]
        and rotary.shape[2] == rotary_sink.shape[1]
        and result.shape[2] == dim == latent_sink.shape[1] == wv.shape[2]
        and latent_sink.shape[0] == rotary_sink.shape[0]
        and wv.ndim == 3
        and maximum.numel() == total.numel() == query.shape[0] * heads
        and query.dtype == rotary.dtype == result.dtype == torch.bfloat16
        and latent_sink.dtype == rotary_sink.dtype == wv.dtype == torch.float32
        and maximum.dtype == total.dtype == torch.float32
        and out_dtype == torch.bfloat16
        and dim == 512
        and heads in (12, 24)
        and latent_sink.shape[0] == wv.shape[1] == 128
        and rotary.shape[2] == 64
        and all(t.device == query.device for t in (rotary, latent_sink, rotary_sink, result, wv, maximum, total))
        and float(scale) > 0
        and all(t.is_contiguous() for t in (query, rotary, latent_sink, rotary_sink, result, wv, maximum, total))
    )


def can_fuse_sink_merge(tokens):
    """The fused kernels are a decode optimisation; large prefills keep the GEMMs."""
    return 0 < tokens <= MAX_FUSED_TOKENS


def fused_sink_merge(
    query,
    rotary,
    latent_sink,
    rotary_sink,
    scale,
    result,
    maximum,
    total,
    wv,
    out_dtype=torch.bfloat16,
):
    """Return [tokens, heads * value_dim] in ``out_dtype``.

    ``query``/``rotary`` are BF16 [T, H, D] and [T, H, RD]; ``result`` is the
    sparse attention context [T, H, D]; ``maximum``/``total`` are the FP32
    softmax statistics with T * H elements. Raises ValueError when the layout
    is not the one the kernels were written for; callers fall back to
    ``merge_sinks`` plus a batched matmul.
    """
    if not _supported(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total, wv, out_dtype):
        raise ValueError("Unsupported OpenPangu sink merge layout")
    tokens, heads, dim = query.shape
    sinks, values = latent_sink.shape[0], wv.shape[1]
    grid = (triton.cdiv(tokens, TOKEN_TILE) * heads,)
    weights = torch.empty((tokens, heads, sinks), dtype=torch.float32, device=query.device)
    joint = torch.empty((tokens, heads, 2), dtype=torch.float32, device=query.device)
    out = torch.empty((tokens, heads * values), dtype=out_dtype, device=query.device)
    _sink_weights_kernel[grid](
        query,
        rotary,
        latent_sink,
        rotary_sink,
        maximum.reshape(-1),
        total.reshape(-1),
        weights,
        joint,
        float(scale),
        tokens,
        heads,
        dim,
        rotary.shape[2],
        sinks,
        TOKEN_TILE,
        32,
    )
    _sink_apply_kernel[grid](
        weights,
        joint,
        latent_sink,
        result,
        wv,
        out,
        tokens,
        heads,
        dim,
        sinks,
        values,
        TOKEN_TILE,
        64,
    )
    return out
