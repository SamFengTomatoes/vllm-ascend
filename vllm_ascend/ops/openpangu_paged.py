# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu Flash paged DSA/SWA for eager prefill and graph decode."""

from functools import lru_cache
from math import prod

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.ops.triton.openpangu_sink import can_fuse_sink_merge, fused_sink_merge


def cache_planes(raw, spec, num_blocks, page_tokens):
    """Use the same plane permutation in every group sharing a physical region.

    An attention page consists of one page in each plane. MoME states only
    borrow the corresponding latent page, never another logical block's rows.
    """
    from vllm.v1.kv_cache_interface import MambaSpec

    widths = (512, 64, 128)
    page_bytes = page_tokens * sum(widths) * 2
    size = page_bytes * num_blocks
    if (
        not isinstance(raw, torch.Tensor)
        or raw.element_size() != 1
        or not raw.is_contiguous()
        or raw.numel() != size
        or spec.page_size_bytes != page_bytes
        or raw.storage_offset() % size
    ):
        raise ValueError("OpenPangu paged MLA needs aligned layer-compact BF16 storage")
    flat = raw.view(torch.bfloat16)
    if isinstance(spec, MambaSpec):
        stride = page_tokens * widths[0]
        if any(dt != flat.dtype for dt in spec.dtypes) or sum(map(prod, spec.shapes)) > stride:
            raise ValueError("MoME state must fit a BF16 latent page")
        pages = flat[: num_blocks * stride].view(num_blocks, stride)
        offset = 0
        result = []
        for shape in spec.shapes:
            size = prod(shape)
            result.append(pages[:, offset : offset + size].view(num_blocks, *shape))
            offset += size
        return tuple(result)
    if spec.dtype != flat.dtype or spec.block_size != page_tokens:
        raise ValueError("Unsupported OpenPangu attention layout")
    return tuple(
        plane.view(num_blocks, page_tokens, 1, width)
        for plane, width in zip(flat.split([num_blocks * page_tokens * w for w in widths]), widths)
    )


def decode_conv(x, weight, pages, slots, flags):
    # All rows are single-token decodes. Only nonzero slots belong to requests.
    idx = slots.long()
    history = pages.index_select(0, idx)
    history = torch.where(flags[:, None, None].bool(), history, 0)
    filtered = history[:, 0].float() * weight[0].float()
    filtered.addcmul_(history[:, 1].float(), weight[1].float())
    filtered.addcmul_(x.float(), weight[2].float())
    updated = torch.stack((history[:, 1], x), dim=1)
    pages[idx] = torch.where((slots > 0)[:, None, None], updated, 0)
    return x + filtered.to(x.dtype)


def verify_conv(x, weight, pages, offsets, slots, positions):
    """Retain two inputs plus all four verification rows in a circular page.

    The next first position already accounts for rejection. Read only its two
    predecessors, never the end of the previous proposal. Store the final six
    distinct writes per request, even for variable-length prefill chunks.
    """
    if pages.size(1) != 6:
        raise ValueError("MTP3 requires a six-row MoME page")
    batch = slots.numel()
    idx = slots.long()
    # Advanced indexing on strided NPU views may materialize every state
    # page. Pack just the current batch with the existing KDA copy kernel.
    pack_active = offsets is not None and pages.device.type == "npu"
    if pack_active:
        from vllm_ascend.ops.triton.kda.conv_state import copy_conv_state

        packed = x.new_empty((batch + 1, 6, x.size(-1)))
        local_slots = torch.empty_like(slots)
        copy_conv_state(pages, packed, slots, offsets, local_slots, write_back=False)
        prev = packed[:batch]
    else:
        prev = pages.index_select(0, idx)
    order = torch.arange(6, device=x.device, dtype=torch.int32)
    if offsets is None:
        first = positions.reshape(batch, 4)[:, 0].int()
    else:
        starts, ends = offsets[:-1].long(), offsets[1:].long()
        first = positions.index_select(0, starts).int()
    valid = (slots > 0)[:, None, None]
    # Rotate into chronological order relative to the next real position.
    read = (first[:, None] + order) % 6
    history = prev.gather(1, read.long().unsqueeze(-1).expand_as(prev))
    history = torch.where(valid & ((first[:, None] + order >= 6).unsqueeze(-1)), history, 0)
    if offsets is None:
        window = torch.cat((history[:, -2:], x.view(batch, 4, -1)), dim=1)
        filtered = window[:, :4].float() * weight[0].float()
        filtered.addcmul_(window[:, 1:5].float(), weight[1].float())
        filtered.addcmul_(window[:, 2:].float(), weight[2].float())
        out = x + filtered.reshape_as(x).to(x.dtype)
        length = 4
    else:
        # Keep the fused variable-length kernel on the prefill path.
        from vllm_ascend.ops.openpangu_mome import openpangu_mome

        state = x.new_zeros((batch + 1, 2, x.size(-1)))
        state[1:].copy_(history[:, -2:])
        local = torch.arange(1, batch + 1, dtype=slots.dtype, device=x.device)
        out = openpangu_mome(x, weight, state, offsets, local, (first > 0).int())
        length = (ends - starts).int()[:, None]
        relative = length + order - 6
        tail = x.index_select(0, (starts[:, None] + relative).clamp_min(0).reshape(-1)).view_as(prev)
        old = history.gather(1, (relative % 6).long().unsqueeze(-1).expand_as(prev))
        window = torch.where((relative >= 0).unsqueeze(-1), tail, old)
    # Row p mod 6 belongs to absolute position p. Invalid rows share slot 0.
    write = (order - (first[:, None] + length)) % 6
    result = window.gather(1, write.long().unsqueeze(-1).expand_as(prev))
    result = torch.where(valid, result, 0)
    if pack_active:
        prev.copy_(result)
        copy_conv_state(pages, packed, slots, offsets, local_slots, write_back=True)
    else:
        pages[idx] = result
    return out


def merge_sinks(query, rotary, latent_sink, rotary_sink, scale, result, maximum, total):
    # SFA supplies max and sum(exp(score - max)) for each token and head.
    # Merge the learned KV sinks using a joint softmax, including their values.
    scores = (query.float() @ latent_sink.float().T + rotary.float() @ rotary_sink.float().T) * scale
    maximum = maximum.reshape(*scores.shape[:2], 1).float()
    total = total.reshape_as(maximum).float()
    shift = torch.maximum(maximum, scores.amax(-1, keepdim=True))
    mass = total * (maximum - shift).exp()
    weights = (scores - shift).exp()
    return (mass * result.float() + weights @ latent_sink.float()) / (mass + weights.sum(-1, keepdim=True))


def _store(plane, slots, rows):
    torch_npu.npu_scatter_nd_update_(plane.view(-1, plane.size(-1)), slots.reshape(-1, 1), rows.contiguous())


def _store_pair(latent, rope, slots, kv, kr):
    """One PA write for two independent BF16 planes, with distinct live slots."""
    torch_npu.npu_scatter_pa_kv_cache(
        kv.contiguous().view(-1, 1, 512),
        kr.contiguous().view(-1, 1, 64),
        latent,
        rope,
        slots.contiguous().view(-1),
        cache_mode="Norm",
    )


def _inference_weights(layer):
    # These tensors depend only on the checkpoint, not on the current pages.
    # Warmup materializes them before graph capture. Keep the value projection
    # and the normalized sink in the same FP32 precision as merge_sinks.
    if not hasattr(layer, "_flash_wv"):
        cfg = layer.cfg
        d, v, k = cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank
        wk, wv = layer.kv_b_proj.weight.view(layer.n, d + v, k).split((d, v), 1)
        sink = layer.kv_a_layernorm(layer.param_sink_compressed_kv)
        layer.register_buffer("_flash_sink", sink.float(), persistent=False)
        layer.register_buffer("_flash_pe", layer.param_sink_k_pe.float(), persistent=False)
        layer.register_buffer("_flash_wk", wk.contiguous(), persistent=False)
        layer.register_buffer("_flash_wv", wv.float().contiguous(), persistent=False)
    return layer._flash_wk, layer._flash_wv, layer._flash_sink, layer._flash_pe


@lru_cache(maxsize=1)
def _rotary_table(device, theta, dim, max_len):
    # The target and all three drafts use the same immutable per-device table.
    # Reserve a final verification window for uncommitted speculative rows.
    freq = theta ** (-torch.arange(0, dim, 2, device=device).float() / dim)
    phase = torch.arange(max_len + 4, device=device)[:, None].float() * freq
    c, s = phase.cos(), phase.sin()
    return torch.cat((c, c, s, s), dim=-1)


def _rotary_rows(table, positions):
    # Read positions on device on every replay, including rejection and slot reuse.
    rows = table.index_select(0, positions)
    cos, sin = rows.view(len(positions), 1, 2, -1).unbind(2)
    return cos.contiguous().unsqueeze(0), sin.contiguous().unsqueeze(0)


def _rotate_cached(x, coefficients, interleaved):
    # Keep coefficients and both products in FP32 as in the reference.
    cos, sin = coefficients
    result = torch_npu.npu_rotary_mul(x.float().unsqueeze(0), cos, sin, rotary_mode="half")
    return result.squeeze(0).to(x.dtype)


def _batch_decode_rope(table, positions, states):
    # One row lookup for the target graph. Padding and rejected positions
    # change on every replay, independently for each MoME group.
    groups = len(states)
    batch = len(states[0])
    count = len(positions)
    live = torch.stack(states)
    masked = torch.where(live[:, :, None] > 0, positions.view(1, batch, -1), 0)
    flags = (masked[:, :, 0] > 0).int().contiguous()
    cos, sin = _rotary_rows(table, masked.flatten())
    # Preserve the original [1, count, 1, dim] layout and singleton strides.
    return [
        (pos, flag, ((c, s), _rotate_cached))
        for pos, flag, c, s in zip(
            masked.view(groups, count).unbind(),
            flags.unbind(),
            cos.view(groups, 1, count, 1, -1).unbind(),
            sin.view(groups, 1, count, 1, -1).unbind(),
            strict=True,
        )
    ]


def _swa_indices(positions, window):
    pos = positions.int().view(-1, 1)
    start = (pos + 1 - window).clamp_min(0)
    idx = start + torch.arange(window, device=pos.device, dtype=torch.int32)
    return torch.where(idx <= pos, idx, -1).unsqueeze(1)


def paged_mla(
    layer,
    meta,
    x,
    positions,
    q,
    qn,
    qr,
    kv,
    kr,
    phase,
    graph,
    *,
    fuse_sink=False,
    omni_fia=None,
    fia_tiling=None,
    omni_prefill_fia=None,
):
    from vllm.model_executor.layers.openpangu_v2 import _rotate

    cfg = layer.cfg
    latent, rope, index = layer.kv_cache
    table = meta.block_tables
    slot = meta.slot_mapping[: len(x)]
    if graph:
        # Graph inputs are views of the runner's live buffers. Null rows use the
        # scheduler's reserved block 0 and do not alias any live request.
        slot = slot.clamp_min(0)
        width = layer.decode_width
        ends = torch.arange(width, len(x) + 1, width, device=x.device, dtype=torch.int32)
        lens = (positions.view(-1, width)[:, -1].int() + 1).clamp_min(width).contiguous()
    else:
        ends = meta.query_start_loc[1:].int().contiguous()
        lens = meta.seq_lens_gpu[: len(ends)].int().contiguous()
    # The scheduler gives each unpadded query a unique writable slot.
    # Graph padding aliases the null page. Never send it to PA scatter.
    paired = (
        not graph
        and layer.paged_mla.paired_store
        and meta.num_prefills > 0
        and len(slot) == len(x) == meta.num_actual_tokens
        and kv.dtype == torch.bfloat16
        and latent.shape[1:] == (128, 1, 512)
        and rope.shape[1:] == (128, 1, 64)
    )
    if paired:
        _store_pair(latent, rope, slot, kv, kr)
    else:
        _store(latent, slot, kv)
        _store(rope, slot, kr)
    if layer.indexer is not None:
        li = layer.indexer
        rotate = _rotate_cached if isinstance(phase, tuple) else _rotate

        def rotate_first(t):
            r = cfg.qk_rope_head_dim
            return torch.cat((rotate(t[..., :r], phase, cfg.rope_interleave), t[..., r:]), dim=-1)

        key = rotate_first(li.k_norm(li.wk(x)).unsqueeze(1)).squeeze(1)
        _store(index, slot, key)
        iq = rotate_first(li.wq_b(q).view(-1, li.heads, li.dim))
        selected, _ = torch_npu.npu_lightning_indexer(
            query=iq.contiguous(),
            key=index,
            weights=li.weights_proj(x),
            actual_seq_lengths_query=ends,
            actual_seq_lengths_key=lens,
            block_table=table,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=li.topk,
            sparse_mode=3,
        )
    elif x.dtype == torch.bfloat16 and ((graph and omni_fia is not None) or (paired and omni_prefill_fia is not None)):
        selected = None
    else:
        selected = _swa_indices(positions, layer.window)
    d = cfg.qk_nope_head_dim
    wk, wv, sink, sink_pe = _inference_weights(layer)
    query = torch.bmm(qn.transpose(0, 1), wk).transpose(0, 1).contiguous()
    scale = (d + cfg.qk_rope_head_dim) ** -0.5
    if selected is None:
        args = (layer, query, qr, ends, lens, table, sink, sink_pe, wv, scale)
        if graph:
            result = omni_fia(*args) if fia_tiling is None else omni_fia(*args, fia_tiling=fia_tiling)
        else:
            # The paired store already ran. A rejected chunk needs only the
            # original window indices, never another KV write.
            result = omni_prefill_fia(*args, prefill_meta=meta)
        if result is not None:
            return result
        selected = _swa_indices(positions, layer.window)
    out, maximum, total = torch.ops._C_ascend.npu_sparse_flash_attention(
        query=query,
        key=latent,
        value=latent,
        sparse_indices=selected,
        scale_value=scale,
        sparse_block_size=1,
        block_table=table,
        actual_seq_lengths_query=ends,
        actual_seq_lengths_kv=lens,
        query_rope=qr.contiguous(),
        key_rope=rope,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=True,
    )
    return sink_projection(query, qr, sink, sink_pe, scale, out, maximum, total, wv, x.dtype, fuse=fuse_sink and graph)


def sink_projection(query, rotary, sink, sink_pe, scale, result, maximum, total, wv, out_dtype, *, fuse=False):
    """Merge the learned sinks and apply the head-wise value projection.

    Decode batches take two fused kernels instead of about fifteen small ops.
    Larger batches keep the GEMM path, which is faster once there are enough
    rows. Both compute the same FP32 expression; they differ only by
    summation order before the final cast.
    """
    if fuse and can_fuse_sink_merge(query.shape[0]):
        try:
            return fused_sink_merge(query, rotary, sink, sink_pe, scale, result, maximum, total, wv, out_dtype)
        except ValueError:
            # Unexpected layout: keep the reference semantics.
            logger.warning_once("OpenPangu sink fusion rejected the layout. Using reference projection.")
    context = merge_sinks(query, rotary, sink, sink_pe, scale, result, maximum, total)
    return torch.bmm(context.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1).flatten(1).to(out_dtype)


def register_paged_mla(
    *, store_mode="legacy", fuse_sink: bool = False, omni_fia: bool = False, omni_prefill_fia: bool = False
):
    from vllm.model_executor.models.openpangu_v2 import OpenPanguPagedMLA

    @OpenPanguPagedMLA.register_oot
    class AscendOpenPanguPagedMLA(OpenPanguPagedMLA):
        paired_store = store_mode == "paired"
        supports_fia_tiling = omni_fia

        def prepare_rotary(self, positions, theta, dim, interleaved, max_len):
            if interleaved or dim != 64 or not max_len or positions.device.type != "npu":
                return super().prepare_rotary(positions, theta, dim, interleaved, max_len)
            # Keep the captured address alive even after another model loads.
            if not hasattr(self, "_rope_table"):
                table = _rotary_table(positions.device, theta, dim, max_len)
                self.register_buffer("_rope_table", table, persistent=False)
                self._rope_theta = theta
            return _rotary_rows(self._rope_table, positions), _rotate_cached

        def prepare_decode_rope(self, positions, states, theta):
            # Use only a table materialized by the regular warmup path.
            table = getattr(self, "_rope_table", None)
            if (
                positions.device.type != "npu"
                or table is None
                or getattr(self, "_rope_theta", None) != theta
                or table.device != positions.device
                or table.dtype != torch.float32
                or table.shape != (131072 + 4, 128)
                or not table.is_contiguous()
            ):
                return None
            return _batch_decode_rope(table, positions, states)

        def forward(self, layer, meta, x, positions, q, qn, qr, kv, kr, phase, graph, *, fia_tiling=None):
            fia = None
            prefill = (
                omni_prefill_fia and self.paired_store and not graph and not torch.npu.is_current_stream_capturing()
            )
            if (omni_fia or prefill) and layer.window == 512 and layer.decode_width == 4:
                from vllm_ascend.ops.openpangu_omni_fia import load_omni_fia

                # Use the ordinary eager warmup after device selection. A graph
                # captured without warmup must not own another graph's constants.
                if not hasattr(self, "_omni_fia") and not torch.npu.is_current_stream_capturing():
                    self._omni_fia = load_omni_fia(layer.kv_cache[0].device)
                    if omni_fia and self._omni_fia is not None:
                        _, wv, sink, sink_pe = _inference_weights(layer)
                        self._omni_fia.prepare_weights(layer, sink, sink_pe, wv)
                fia = getattr(self, "_omni_fia", None)
            return paged_mla(
                layer,
                meta,
                x,
                positions,
                q,
                qn,
                qr,
                kv,
                kr,
                phase,
                graph,
                fuse_sink=fuse_sink,
                omni_fia=fia if omni_fia else None,
                fia_tiling=fia_tiling,
                omni_prefill_fia=fia if prefill else None,
            )
