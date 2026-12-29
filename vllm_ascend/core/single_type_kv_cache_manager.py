# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend allocation notifications for circular state sharing physical pages."""

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    SinkFullAttentionManager,
)
from vllm.v1.kv_cache_interface import KVCacheSpec


def _resolve_sink_len(manager: SinkFullAttentionManager, kv_cache_arg) -> int:
    """Resolve ``sink_len`` from either vLLM's ``manager_config.params`` or legacy ``kv_cache_spec``."""
    manager_cfg = getattr(manager, "manager_config", None)
    params = getattr(manager_cfg, "params", None) if manager_cfg is not None else None
    sink_len = getattr(params, "sink_len", None)
    if sink_len is None:
        sink_len = getattr(kv_cache_arg, "sink_len", None)
    if sink_len is None or sink_len <= 0 or sink_len % manager.block_size != 0:
        raise ValueError(
            f"SinkFullAttentionManager requires positive block-aligned sink_len, "
            f"got sink_len={sink_len}, block_size={manager.block_size}"
        )
    return int(sink_len)


def reserve_sink_blocks(manager: SinkFullAttentionManager, kv_cache_arg) -> list:
    """Pop and retain static attention-sink blocks from the block pool's free queue."""
    sink_len = _resolve_sink_len(manager, kv_cache_arg)
    num_sink_blocks = sink_len // manager.block_size
    sink_blocks = manager.block_pool.free_block_queue.popleft_n(num_sink_blocks)
    manager.sink_blocks = sink_blocks
    return sink_blocks


class AscendSinkFullAttentionManager(SinkFullAttentionManager):
    """SinkFullAttentionManager that reserves permanent attention-sink blocks at init."""

    def __init__(self, kv_cache_group, **kwargs) -> None:
        super().__init__(kv_cache_group, **kwargs)
        self.sink_blocks = reserve_sink_blocks(self, kv_cache_group)

    @property
    def num_sink_blocks(self) -> int:
        return len(self.sink_blocks)


class AscendCircularBufferManager(CircularBufferManager):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        block_pool: BlockPool,
        enable_caching: bool,
        kv_cache_group_id: int,
        scheduler_block_size: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
        needs_kv_cache_zeroing: bool = False,
        max_admission_blocks_per_request: int | None = None,
    ) -> None:
        super().__init__(
            kv_cache_spec,
            block_pool,
            enable_caching,
            kv_cache_group_id,
            scheduler_block_size,
            dcp_world_size,
            pcp_world_size,
            needs_kv_cache_zeroing,
            max_admission_blocks_per_request,
        )
        # Ascend zeroes every physical backing of a recycled block ID. Ring
        # allocations must report IDs too, even when the last owner was an
        # attention group. The upstream ring manager excludes these IDs.
        self._record_new_block_ids = needs_kv_cache_zeroing
