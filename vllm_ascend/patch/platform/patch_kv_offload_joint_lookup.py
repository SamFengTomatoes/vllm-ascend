# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Platform patch enabling hybrid HBM -> DDR joint prefix lookup for KV offloading.

For hybrid models (e.g. Full Attention + Mamba/SWA) with native KV offloading,
different KV cache groups can hit different prefix lengths in HBM. Upstream
``KVCacheManager.get_computed_blocks`` collapses the local hit to a single
scalar length and discards per-group HBM progress, causing
``OffloadingConnectorScheduler`` to re-query DDR from the scalar min and abort
the entire external hit if a leading HBM group is absent from DDR.

This patch records each group's actual HBM hit length on
``request.local_computed_tokens_per_group`` when an ``OffloadingConnector`` is
active on a hybrid model, allowing ``AscendOffloadingConnectorScheduler`` to
continue each group's DDR lookup from its own HBM boundary.
"""

from __future__ import annotations

from typing import Any

from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
    OffloadingConnector,
)
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


def is_offloading_connector(conn: Any) -> bool:
    """Return True if *conn* is (or wraps) a native OffloadingConnector."""
    if conn is None:
        return False
    children = conn._connectors if isinstance(conn, MultiConnector) else (conn,)
    return any(isinstance(child, OffloadingConnector) for child in children)


def local_hits_from_blocks(kv_cache_groups, blocks: KVCacheBlocks) -> tuple[int, ...]:
    """Compute per-group HBM hit token counts from *blocks*."""
    return tuple(
        len(group_blocks) * kv_cache_groups[i].kv_cache_spec.block_size
        for i, group_blocks in enumerate(blocks.blocks)
    )


_orig_scheduler_init = Scheduler.__init__
_orig_get_computed_blocks = KVCacheManager.get_computed_blocks


def _patched_scheduler_init(self: Scheduler, *args: Any, **kwargs: Any) -> None:
    _orig_scheduler_init(self, *args, **kwargs)
    self.kv_cache_manager._ascend_is_offloading_connector = is_offloading_connector(
        self.connector
    )


def _patched_get_computed_blocks(
    self: KVCacheManager,
    request: Request,
    max_cache_hit_length: int | None = None,
) -> tuple[KVCacheBlocks, int, int]:
    if not getattr(self, "_ascend_is_offloading_connector", False):
        return _orig_get_computed_blocks(self, request, max_cache_hit_length)

    coordinator = self.coordinator
    fa_group_id = getattr(coordinator, "full_attention_group_id", None)
    if not (
        getattr(self.kv_cache_config, "has_mamba_layers", False)
        and isinstance(coordinator, HybridKVCacheCoordinator)
        and fa_group_id is not None
    ):
        return _orig_get_computed_blocks(self, request, max_cache_hit_length)

    if not self.prefix_cache_lookup_enabled(request):
        request.local_computed_tokens_per_group = None
        return self.empty_kv_cache_blocks, 0, 0

    resolved_max_hit = request.get_max_cache_hit_length(max_cache_hit_length)
    computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
        request.block_hashes, resolved_max_hit, request.num_tokens
    )
    if not per_group_hits or any(
        hit > per_group_hits[fa_group_id] for hit in per_group_hits
    ):
        request.local_computed_tokens_per_group = None
        return _orig_get_computed_blocks(self, request, max_cache_hit_length)

    fa_hit = per_group_hits[fa_group_id]
    hit_diverged = min(per_group_hits) < fa_hit
    sched_block_size = getattr(coordinator, "scheduler_block_size", 1) or 1
    if hit_diverged and fa_hit % sched_block_size != 0:
        request.local_computed_tokens_per_group = None
        return _orig_get_computed_blocks(self, request, max_cache_hit_length)

    blocks = self.create_kv_cache_blocks(computed)
    per_group = local_hits_from_blocks(self.kv_cache_config.kv_cache_groups, blocks)
    request.local_computed_tokens_per_group = per_group
    num_local = min(per_group) if per_group else 0
    return blocks, num_local, 0


Scheduler.__init__ = _patched_scheduler_init  # type: ignore[method-assign]
KVCacheManager.get_computed_blocks = _patched_get_computed_blocks  # type: ignore[method-assign]
