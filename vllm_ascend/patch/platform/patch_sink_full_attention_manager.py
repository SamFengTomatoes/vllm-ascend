# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Platform patch ensuring SinkFullAttentionManager reserves static attention-sink blocks."""

from __future__ import annotations

from vllm.v1.core.single_type_kv_cache_manager import SinkFullAttentionManager

from vllm_ascend.core.single_type_kv_cache_manager import reserve_sink_blocks

_orig_sink_init = SinkFullAttentionManager.__init__


def _patched_sink_full_attention_init(
    self: SinkFullAttentionManager,
    kv_cache_group,
    **kwargs,
) -> None:
    _orig_sink_init(self, kv_cache_group, **kwargs)
    if not hasattr(self, "sink_blocks"):
        reserve_sink_blocks(self, kv_cache_group)


SinkFullAttentionManager.__init__ = _patched_sink_full_attention_init  # type: ignore[method-assign]
