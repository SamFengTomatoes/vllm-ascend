# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu Flash paged DSA/SWA for eager prefill and graph decode."""

from math import prod

import torch
import torch_npu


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


def paged_mla(layer, meta, x, positions, q, qn, qr, kv, kr, phase, graph):
    from vllm.model_executor.layers.openpangu_v2 import _rotate

    cfg = layer.cfg
    latent, rope, index = layer.kv_cache
    table = meta.block_tables
    slot = meta.slot_mapping[: len(x)]
    if graph:
        # Graph inputs are views of the runner's live buffers. Null rows use the
        # scheduler's reserved block 0 and do not alias any live request.
        slot = slot.clamp_min(0)
        ends = torch.arange(1, len(x) + 1, device=x.device, dtype=torch.int32)
        lens = positions.int() + 1
    else:
        ends = meta.query_start_loc[1:].int().contiguous()
        lens = meta.seq_lens_gpu[: len(ends)].int().contiguous()
    _store(latent, slot, kv)
    _store(rope, slot, kr)
    if layer.indexer is not None:
        li = layer.indexer

        def rotate_first(t):
            r = cfg.qk_rope_head_dim
            return torch.cat((_rotate(t[..., :r], phase, cfg.rope_interleave), t[..., r:]), dim=-1)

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
    else:
        pos = positions.int().view(-1, 1)
        start = (pos + 1 - layer.window).clamp_min(0)
        idx = start + torch.arange(layer.window, device=x.device, dtype=torch.int32)
        selected = torch.where(idx <= pos, idx, -1).unsqueeze(1)
    d, v, k = cfg.qk_nope_head_dim, cfg.v_head_dim, cfg.kv_lora_rank
    wk, wv = layer.kv_b_proj.weight.view(layer.n, d + v, k).split((d, v), 1)
    query = torch.bmm(qn.transpose(0, 1), wk).transpose(0, 1).contiguous()
    scale = (d + cfg.qk_rope_head_dim) ** -0.5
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
    context = merge_sinks(
        query,
        qr,
        layer.kv_a_layernorm(layer.param_sink_compressed_kv),
        layer.param_sink_k_pe,
        scale,
        out,
        maximum,
        total,
    )
    return torch.bmm(context.transpose(0, 1), wv.float().transpose(1, 2)).transpose(0, 1).flatten(1).to(x.dtype)


def register_paged_mla():
    from vllm.model_executor.models.openpangu_v2 import OpenPanguPagedMLA

    @OpenPanguPagedMLA.register_oot
    class AscendOpenPanguPagedMLA(OpenPanguPagedMLA):
        def forward(self, layer, *args):
            return paged_mla(layer, *args)
