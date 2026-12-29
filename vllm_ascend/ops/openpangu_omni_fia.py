# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional OmniInfer-style SWA decode for the validated 910B4 TP4 layout."""

from functools import lru_cache

import torch
import torch_npu
from vllm.logger import logger

_BATCH, _WIDTH, _HEADS = 8, 4, 12
_TOKENS = _BATCH * _WIDTH
_LATENT, _ROPE, _VALUE = 512, 64, 128
_WINDOW, _PAGE, _SINKS = 512, 128, 128
_MAX_BLOCKS = 1024
_MASK_SIZE = 2048
_CORES = (20, 40)


@lru_cache(maxsize=1)
def load_omni_fia(device):
    """Resolve the optional extension after worker device selection, once per device."""
    if device.type != "npu" or torch.npu.get_device_name(device) != "Ascend910B4":
        return None
    props = torch.npu.get_device_properties(device)
    if (getattr(props, "cube_core_num", 0), getattr(props, "vector_core_num", 0)) != _CORES:
        return None
    try:
        import omni_custom_ops  # noqa: F401  # Registers torch.ops.custom in this worker.

        metadata = torch.ops.custom._npu_fused_infer_attention_sink_metadata
        attention = torch.ops.custom.npu_fused_infer_attention_sink
        project = torch_npu.npu_transpose_batchmatmul
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        logger.warning("OpenPangu Omni FIA unavailable, using sparse attention: %s", exc)
        return None
    mask = torch.ones(_MASK_SIZE, _MASK_SIZE, dtype=torch.bool, device=device).triu_(1)
    return _OmniFIA(mask, metadata, attention, project)


class _OmniFIA:
    def __init__(self, mask, metadata, attention, project):
        self.mask = mask
        self.metadata = metadata
        self.attention = attention
        self.project = project

    @staticmethod
    def prepare_weights(layer, sink, sink_pe, wv):
        # Only checkpoint-derived tensors are persistent across replays. Keep the
        # original FP32 weights for the fallback and avoid repacking V each step.
        if not hasattr(layer, "_omni_vt"):
            layer.register_buffer("_omni_ks", sink.bfloat16().contiguous().unsqueeze(1), persistent=False)
            layer.register_buffer("_omni_rs", sink_pe.bfloat16().contiguous().unsqueeze(1), persistent=False)
            layer.register_buffer("_omni_vt", wv.bfloat16().transpose(1, 2).contiguous(), persistent=False)

    def __call__(self, layer, query, qr, ends, lens, table, sink, sink_pe, wv, scale, *, fia_tiling=None):
        latent, rope, _ = layer.kv_cache
        if (
            layer.indexer is not None
            or layer.window != _WINDOW
            or layer.decode_width != _WIDTH
            or query.shape != (_TOKENS, _HEADS, _LATENT)
            or qr.shape != (_TOKENS, _HEADS, _ROPE)
            or latent.shape[1:] != (_PAGE, 1, _LATENT)
            or rope.shape != (latent.shape[0], _PAGE, 1, _ROPE)
            or sink.shape != (_SINKS, _LATENT)
            or sink_pe.shape != (_SINKS, _ROPE)
            or wv.shape != (_HEADS, _VALUE, _LATENT)
            or table.shape != (_BATCH, _MAX_BLOCKS)
            or table.dtype != torch.int32
            or ends.shape != (_BATCH,)
            or lens.shape != (_BATCH,)
            or any(t.dtype != torch.bfloat16 for t in (query, qr, latent, rope))
            or any(not t.is_contiguous() for t in (query, latent, rope, table))
            or self.mask.device != query.device
        ):
            return None
        # This runs during warmup/capture only. Never replay full-core tiling on a restricted stream.
        stream = None
        if query.device.type == "npu" and hasattr(torch.npu, "get_stream_limit"):
            stream = torch.npu.current_stream()
            limit = torch.npu.get_stream_limit(stream)
            if (limit["cube_core_num"], limit["vector_core_num"]) != _CORES:
                return None

        elif query.device.type == "npu":
            fia_tiling = None

        if not hasattr(layer, "_omni_vt"):
            if query.device.type == "npu" and torch.npu.is_current_stream_capturing():
                return None
            self.prepare_weights(layer, sink, sink_pe, wv)

        # OmniInfer npu_pangu.py _swa_sink_metadata_args uses an inclusive window.
        # Unlike its TND_NTD path, this extension returns TND directly.
        ends, lens = ends.long(), lens.long()
        layout = dict(input_layout="TND", sparse_mode=4, pre_tokens=_WINDOW - 1, next_tokens=0, block_size=_PAGE)
        # One forward-local dictionary per proven length source. This
        # instance only supports the fixed layout, window and cores above.
        cached = fia_tiling.get(self) if fia_tiling is not None else None
        if cached is not None and cached[0] == stream:
            metadata = cached[1]
        else:
            metadata = self.metadata(
                _HEADS,
                1,
                _LATENT,
                _LATENT,
                actual_seq_lengths=ends,
                actual_seq_lengths_kv=lens,
                batch_size=_BATCH,
                input_layout_kv="BnBsH",
                k_sink_num=_SINKS,
                rope_head_dim=_ROPE,
                aic_core_num=_CORES[0],
                aiv_core_num=_CORES[1],
                **layout,
            )
            if fia_tiling is not None:
                fia_tiling[self] = (stream, metadata)
        kv = latent.squeeze(2)
        out = self.attention(
            query,
            kv,
            kv,
            query_rope=qr.contiguous(),
            key_rope=rope.squeeze(2),
            atten_mask=self.mask,
            actual_seq_qlen=ends,
            actual_seq_kvlen=lens,
            block_table=table,
            key_sink=layer._omni_ks,
            key_rope_sink=layer._omni_rs,
            value_sink=layer._omni_ks,
            meta_data=metadata,
            num_query_heads=_HEADS,
            num_key_value_heads=1,
            softmax_scale=scale,
            inner_precise=0,
            return_softmax_lse=False,
            **layout,
        )[0]
        projected = self.project(out, layer._omni_vt, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2))
        return projected.reshape(_TOKENS, _HEADS * _VALUE).contiguous()
