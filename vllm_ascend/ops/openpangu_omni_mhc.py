# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional OmniInfer-style intra-block RMS/Post/Pre/RMS fusion."""

import logging
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_ops(device):
    if device.type != "npu" or torch.npu.get_device_name(device) != "Ascend910B4":
        return None
    try:
        import omni_custom_ops  # noqa: F401

        from vllm_ascend.ops.triton.openpangu_omni_sinkhorn import sinkhorn4

        return torch.ops.custom.npu_ai_infra_mega_mhc, sinkhorn4
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        logger.warning("OpenPangu Mega mHC unavailable, using separate Post and Pre: %s", exc)
        return None


def try_mega_mhc(mixer, output, streams, post, mix, post_norm, pre_norm, *, verify=True):
    """Use the MLP mixer for Pre. The incoming gates belong to attention."""
    rows = streams.shape[0]
    if (
        (verify and rows != 32)
        or streams.shape != (rows, 4, 2560)
        or output.shape != (rows, 2560)
        or post.shape != (rows, 4)
        or mix.shape != (rows, 4, 4)
        or streams.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or post.dtype != torch.float32
        or mix.dtype != torch.float32
        or mixer.streams != 4
        or mixer.steps != 20
        or mixer.eps != 1e-6
        or mixer.norm_eps != 1e-6
        or mixer.phi.weight.shape != (24, 10240)
        or mixer.norm_gamma.shape != (10240,)
        or mixer.branch_alpha.shape != (3,)
        or mixer.branch_beta.shape != (24,)
        or mixer.branch_alpha.dtype != torch.float32
        or mixer.branch_beta.dtype != torch.float32
    ):
        return None
    for norm in (post_norm, pre_norm):
        if (
            norm.variance_epsilon != 1e-5
            or norm.weight.shape != (2560,)
            or norm.weight.dtype not in (torch.bfloat16, torch.float32)
            or getattr(norm, "bias_loaded", False)
        ):
            return None

    # A graph must never own persistent constants consumed by other graphs.
    # The ordinary eager pass can prepare these even with a different batch.
    if (
        not hasattr(mixer, "_mega_pre_gamma")
        and output.device.type == "npu"
        and torch.npu.is_current_stream_capturing()
    ):
        return None
    ops = _load_ops(output.device)
    if ops is None:
        return None
    mega, sinkhorn = ops
    # Reuse the existing hc_pre_v2 gamma fold on the same mixer. Only
    # checkpoint-derived weights survive capture, never a batch's residuals.
    if not hasattr(mixer, "_hc_fn"):
        mixer.register_buffer("_hc_fn", mixer.phi.weight.float() * mixer.norm_gamma, persistent=False)
    if not hasattr(mixer, "_mega_pre_gamma"):
        mixer.register_buffer("_mega_pre_gamma", pre_norm.weight.detach().float(), persistent=False)
        mixer.register_buffer("_mega_post_gamma", post_norm.weight.detach().float(), persistent=False)

    if not verify:
        return None

    hidden, gate, scores, residual = mega(
        output,
        streams.contiguous(),  # The first block expands the embedding across streams.
        post,
        mix,
        mixer._hc_fn,
        mixer.branch_alpha,
        mixer.branch_beta,
        mixer._mega_pre_gamma,
        mixer._mega_post_gamma,
        None,
        norm_eps=pre_norm.variance_epsilon,
        mhc_pre_norm_eps=mixer.norm_eps,
        hc_eps=mixer.eps,
        compute_mode=0,
    )
    # Mega mHC returns raw scores, not the stochastic mixing matrix.
    return hidden, gate, sinkhorn(scores), residual
