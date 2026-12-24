# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused four-token MoME verification on strided scheduler pages."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _verify_kernel(
    X,
    Weight,
    State,
    Slots,
    Positions,
    Out,
    CHANNELS: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    # A program owns a disjoint channel tile for one request. In the six-row
    # ring the two history rows never overlap the four new writes. A rejected
    # suffix is overwritten next time using the accepted absolute position.
    pid = tl.program_id(0)
    request = pid // (CHANNELS // TILE)
    channel = pid % (CHANNELS // TILE) * TILE + tl.arange(0, TILE)
    slot = tl.load(Slots + request).to(tl.int32)
    first = tl.load(Positions + request * 4).to(tl.int32)
    base = State + tl.maximum(slot, 0).to(tl.int64) * PAGE
    r = first % 6
    a = tl.load(base + ((r + 4) % 6) * CHANNELS + channel)
    b = tl.load(base + ((r + 5) % 6) * CHANNELS + channel)
    a = tl.where((first >= 2) & (slot > 0), a.to(tl.float32), 0.0)
    b = tl.where((first >= 1) & (slot > 0), b.to(tl.float32), 0.0)
    # Match the reference page on recycled slots, including unwritten
    # predecessors. Otherwise rows 4/5 could retain the previous request.
    tl.store(base + ((r + 4) % 6) * CHANNELS + channel, a, mask=(first < 2) & (slot > 0))
    tl.store(base + ((r + 5) % 6) * CHANNELS + channel, b, mask=(first < 1) & (slot > 0))
    w0 = tl.load(Weight + channel).to(tl.float32)
    w1 = tl.load(Weight + CHANNELS + channel).to(tl.float32)
    w2 = tl.load(Weight + 2 * CHANNELS + channel).to(tl.float32)
    for step in tl.static_range(4):
        i = (request * 4 + step) * CHANNELS + channel
        src = tl.load(X + i)
        value = src.to(tl.float32)
        filtered = (a * w0 + b * w1 + value * w2).to(tl.bfloat16)
        tl.store(Out + i, src + filtered)
        tl.store(base + ((r + step) % 6) * CHANNELS + channel, src, mask=slot > 0)
        a = b
        b = value


def verify_window(x, weight, pages, slots, positions):
    """Consume contiguous BF16 inputs and a noncontiguous [page, 6, C] view."""
    batch = slots.numel()
    channels = x.shape[-1]
    tile = 128
    if (
        x.dtype != torch.bfloat16
        or x.shape != (4 * batch, channels)
        or weight.dtype != x.dtype
        or weight.shape != (3, channels)
        or pages.dtype != x.dtype
        or pages.shape[1:] != (6, channels)
        or pages.stride()[1:] != (channels, 1)
        or channels % tile
        or positions.numel() != batch * 4
        or not all(t.is_contiguous() for t in (x, weight, slots, positions))
    ):
        raise ValueError("Invalid OpenPangu four-token verification layout")
    out = torch.empty_like(x)
    _verify_kernel[(batch * (channels // tile),)](
        x, weight, pages, slots, positions, out, channels, pages.stride(0), tile
    )
    return out


@triton.jit
def _stage_prefill(
    X,
    State,
    Slots,
    Starts,
    Positions,
    Initial,
    CHANNELS: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
):
    # A program owns the same channel range in all six physical rows.
    pid = tl.program_id(0)
    request = pid // (CHANNELS // TILE)
    channel = pid % (CHANNELS // TILE) * TILE + tl.arange(0, TILE)
    slot = tl.load(Slots + request).to(tl.int32)
    start = tl.load(Starts + request).to(tl.int32)
    end = tl.load(Starts + request + 1).to(tl.int32)
    first = tl.load(Positions + start, mask=end > start, other=0).to(tl.int32)
    live = (slot > 0) & (end > start)
    base = State + tl.maximum(slot, 0).to(tl.int64) * PAGE
    # Read both committed predecessors before overwriting the ring. The
    # variable-length AscendC convolution consumes a dense two-row history.
    for i in tl.static_range(2):
        row = (first + 4 + i) % 6
        prev = tl.load(base + row * CHANNELS + channel, mask=live & (first + i >= 2), other=0)
        tl.store(Initial + ((request + 1) * 2 + i) * CHANNELS + channel, prev)
    # Map the six most recent absolute positions to disjoint ring rows.
    # Negative positions clear stale history when a page changes owner.
    for i in tl.static_range(6):
        pos = first + end - start + i - 6
        row = (pos + 6) % 6
        write = live & ((pos >= first) | (pos < 0))
        value = tl.load(X + tl.maximum(end + i - 6, 0) * CHANNELS + channel, mask=pos >= first, other=0)
        tl.store(base + row * CHANNELS + channel, value, mask=write)


def prefill_window(x, weight, pages, offsets, slots, positions, flags):
    """Stage active history and commit the input suffix before AscendC convolution."""
    from vllm_ascend.ops.openpangu_mome import openpangu_mome

    channels = x.shape[-1]
    batch = slots.numel()
    tile = 128
    if (
        pages.shape[1:] != (6, channels)
        or pages.stride()[1:] != (channels, 1)
        or pages.dtype != x.dtype
        or channels % tile
        or offsets.numel() != batch + 1
        or positions.numel() != x.shape[0]
        or not all(t.is_contiguous() for t in (x, slots, positions, offsets))
    ):
        raise ValueError("Invalid OpenPangu prefill state layout")
    state = x.new_zeros((batch + 1, 2, channels))
    _stage_prefill[(batch * (channels // tile),)](
        x, pages, slots, offsets, positions, state, channels, pages.stride(0), tile
    )
    local = torch.arange(1, batch + 1, dtype=slots.dtype, device=x.device)
    return openpangu_mome(x, weight, state, offsets, local, flags)
