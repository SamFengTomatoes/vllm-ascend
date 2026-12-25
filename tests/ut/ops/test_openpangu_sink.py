# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm_ascend.ops.openpangu_paged as paged
from vllm_ascend.ops.triton import openpangu_sink

HEADS, DIM, SINKS, VALUES = 12, 512, 128, 128


def _inputs(tokens, lse_shape):
    torch.manual_seed(tokens)
    device = "npu"
    query = torch.randn(tokens, HEADS, DIM, device=device).to(torch.bfloat16)
    rotary = torch.randn(tokens, HEADS, 64, device=device).to(torch.bfloat16)
    sink = torch.randn(SINKS, DIM, device=device)
    sink_pe = torch.randn(SINKS, 64, device=device)
    result = torch.randn(tokens, HEADS, DIM, device=device).to(torch.bfloat16)
    # The sparse attention kernel reports [batch, tokens, heads] FP32 statistics.
    maximum = -torch.rand(lse_shape, device=device) * 20
    total = torch.rand(lse_shape, device=device) * 5000
    wv = torch.randn(HEADS, VALUES, DIM, device=device)
    return query, rotary, sink, sink_pe, (DIM + 64) ** -0.5, result, maximum, total, wv


def _reference(query, rotary, sink, sink_pe, scale, result, maximum, total, wv):
    context = paged.merge_sinks(query, rotary, sink, sink_pe, scale, result, maximum, total)
    return torch.bmm(context.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1).flatten(1).to(torch.bfloat16)


def _assert_same_up_to_rounding(got, expected):
    """Identical after the BF16 cast, except where summation order rounds next door."""
    assert got.shape == expected.shape
    assert got.dtype == expected.dtype == torch.bfloat16
    assert not torch.isnan(got.float()).any()
    different = (got != expected).float().mean().item()
    assert different < 1e-3
    # One BF16 step is 2**-8 relative; allow two plus a floor near zero.
    tolerance = expected.float().abs() * 2**-6 + 1e-5
    assert (got.float() - expected.float()).abs().le(tolerance).all()


@pytest.mark.parametrize(
    "tokens,lse_shape",
    [
        (32, (1, 32, 12)),
        (4, (1, 4, 12)),
        (8, (1, 8, 12)),
        (16, (1, 16, 12)),
        (20, (1, 20, 12)),
        (96, (1, 96, 12)),
        (32, (32, 12)),
    ],
)
def test_fused_matches_reference(tokens, lse_shape):
    args = _inputs(tokens, lse_shape)
    got = openpangu_sink.fused_sink_merge(*args)
    _assert_same_up_to_rounding(got, _reference(*args))


def test_fused_rejects_other_layouts():
    args = list(_inputs(32, (1, 32, 12)))
    args[0] = args[0].float()
    with pytest.raises(ValueError):
        openpangu_sink.fused_sink_merge(*args)


def test_decode_uses_fused_and_large_batches_do_not(monkeypatch):
    calls = []
    real = openpangu_sink.fused_sink_merge

    def spy(*args):
        calls.append(args[0].shape[0])
        return real(*args)

    monkeypatch.setattr(paged, "fused_sink_merge", spy)
    for tokens in (32, 512):
        args = _inputs(tokens, (1, tokens, 12))
        _assert_same_up_to_rounding(paged.sink_projection(*args, torch.bfloat16, fuse=True), _reference(*args))
    assert calls == [32]


def test_unexpected_layout_falls_back(monkeypatch):
    args = list(_inputs(32, (1, 32, 12)))
    args[2] = args[2].to(torch.bfloat16)
    _assert_same_up_to_rounding(paged.sink_projection(*args, torch.bfloat16, fuse=True), _reference(*args))


def test_switch_keeps_reference(monkeypatch):
    def fail(*args):
        raise AssertionError("fused kernel must not run when disabled")

    monkeypatch.setattr(paged, "fused_sink_merge", fail)
    args = _inputs(32, (1, 32, 12))
    _assert_same_up_to_rounding(paged.sink_projection(*args, torch.bfloat16), _reference(*args))


def test_token_limit():
    assert openpangu_sink.can_fuse_sink_merge(openpangu_sink.MAX_FUSED_TOKENS)
    assert not openpangu_sink.can_fuse_sink_merge(openpangu_sink.MAX_FUSED_TOKENS + 1)
