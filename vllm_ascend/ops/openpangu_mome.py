# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""OpenPangu V2 MoME for packed, unpadded prefill and decode batches."""

import torch


def pack_mome_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert a checkpoint depthwise kernel [C, 1, W] to AscendC [W, C] once."""
    if weight.ndim != 3 or weight.shape[1] != 1 or weight.shape[2] != 3:
        raise ValueError("Expected Flash MoME weight [channels, 1, 3]")
    return weight[:, 0].T.contiguous()


def openpangu_mome(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    state: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
) -> torch.Tensor:
    """Update the raw two-token histories and add the convolution to the input.

    Callers supply one distinct nonzero slot per live request, no padding, and
    separate state for each of the three projections. Clear has_initial_state
    when a slot is recycled. The variable-length kernel also handles one-token
    chunks so a batch may mix new requests and continuations.
    """
    if x.ndim != 2 or packed_weight.shape != (3, x.shape[1]):
        raise ValueError("Expected [tokens, channels] input and packed [3, channels] weight")
    if state.ndim != 3 or state.shape[1:] != (2, x.shape[1]):
        raise ValueError("Expected MoME state [slots, 2, channels]")
    if state.dtype != x.dtype or packed_weight.dtype != x.dtype:
        raise ValueError("MoME input, weight and state must have the same dtype")
    batch = cache_indices.numel()
    if cache_indices.shape != (batch,) or has_initial_state.shape != (batch,) or query_start_loc.shape != (batch + 1,):
        raise ValueError("Expected one slot and initial state flag per sequence")
    if x.shape[0] == 0:
        return torch.empty_like(x)
    if not batch:
        raise ValueError("Nonempty MoME input requires request metadata")
    from fla_npu.ops.ascendc import causal_conv1d_fn

    # Padded hybrid pages are strided. AscendC can silently materialize
    # a contiguous temporary, losing mutations. Stage live slots only and
    # keep the extra slot zero reserved for the backend's null block.
    kernel_state = state
    kernel_indices = cache_indices
    if not state.is_contiguous():
        kernel_state = state.new_empty((batch + 1, 2, x.shape[1]))
        kernel_state[1:].copy_(state.index_select(0, cache_indices.long()))
        kernel_indices = torch.arange(1, batch + 1, dtype=cache_indices.dtype, device=x.device)

    filtered = causal_conv1d_fn(
        x.contiguous(),
        packed_weight,
        None,
        conv_states=kernel_state,
        query_start_loc=query_start_loc,
        cache_indices=kernel_indices,
        has_initial_state=has_initial_state,
        activation=None,
        pad_slot_id=-1,
        null_block_id=0,
    )
    if kernel_state is not state:
        state[cache_indices.long()] = kernel_state[1:]
    return x + filtered


def register_openpangu_mome(*, fuse_mhc: bool = False, omni_mhc: bool = False):
    from vllm.model_executor.models.openpangu_v2 import OpenPanguSlotConv

    @OpenPanguSlotConv.register_oot
    class AscendOpenPanguSlotConv(OpenPanguSlotConv):
        def forward(self, op, x, pages, offsets, slots, flags, positions=None, block_size=None):
            if not hasattr(op, "_packed_weight"):
                op.register_buffer("_packed_weight", pack_mome_weight(op.weight), persistent=False)
            if block_size is not None:
                from vllm_ascend.ops.triton.openpangu_mome import checkpoint_window

                return checkpoint_window(x, op._packed_weight, pages, offsets, slots, positions, flags, block_size)
            if positions is not None:
                if offsets is None and x.dtype == torch.bfloat16:
                    from vllm_ascend.ops.triton.openpangu_mome import verify_window

                    return verify_window(x, op._packed_weight, pages, slots, positions)
                if offsets is not None and x.dtype == torch.bfloat16:
                    from vllm_ascend.ops.triton.openpangu_mome import prefill_window

                    return prefill_window(x, op._packed_weight, pages, offsets, slots, positions, flags)
                from vllm_ascend.ops.openpangu_paged import verify_conv

                return verify_conv(x, op._packed_weight, pages, offsets, slots, positions)
            if offsets is None:
                from vllm_ascend.ops.openpangu_paged import decode_conv

                return decode_conv(x, op._packed_weight, pages, slots, flags)
            return openpangu_mome(x, op._packed_weight, pages, offsets, slots, flags)

    if fuse_mhc:
        from vllm.model_executor.models.openpangu_v2 import OpenPanguBlockMHC

        @OpenPanguBlockMHC.register_oot
        class AscendOpenPanguBlockMHC(OpenPanguBlockMHC):
            if omni_mhc:
                from vllm_ascend.ops.openpangu_omni_mhc import try_mega_mhc as try_post_pre

            def forward(self, streams):
                if self.streams != 4 or streams.dtype != torch.bfloat16:
                    return super().forward(streams)
                # Fold per-channel RMS gamma into the projection once, after loading.
                if not hasattr(self, "_hc_fn"):
                    self.register_buffer("_hc_fn", self.phi.weight.float() * self.norm_gamma, persistent=False)
                return torch.ops._C_ascend.npu_hc_pre_v2(
                    streams.contiguous(),
                    self._hc_fn,
                    self.branch_alpha,
                    self.branch_beta,
                    self.streams,
                    self.steps,
                    self.norm_eps,
                    self.eps,
                )

            def expand(self, streams, output, post, mix):
                if self.streams != 4 or streams.dtype != torch.bfloat16:
                    return super().expand(streams, output, post, mix)
                return torch.ops._C_ascend.npu_hc_post(
                    output.unsqueeze(0), streams.contiguous().unsqueeze(0), post.unsqueeze(0), mix.unsqueeze(0)
                ).squeeze(0)
