# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend scheduler-side overrides for vLLM's native offloading connector.

Provides two capabilities on top of upstream ``OffloadingConnectorScheduler``
(compatible with both ``proj/openpangu2-flash-910b4`` and newer vLLM ``main``):
1. Hybrid HBM -> DDR joint prefix lookup: each KV cache group continues its
   DDR lookup from its own HBM prefix hit length rather than the scalar min
   across groups, and ``update_state_after_alloc`` loads only the suffix
   missing from each group's HBM prefix.
2. EAGLE / MTP volatile trailing chunk exclusion: both store-candidate
   selection and store-cursor advancement route through the same
   ``storeable_num_chunks`` bound so the volatile trailing chunk of a draft
   attention group is never offered for store and the cursor never skips past
   it.
"""

from __future__ import annotations

import types
from typing import Any

from typing_extensions import override
from vllm.config import VllmConfig
import vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler as _upstream_sched_mod
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    TransferJob,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
    logger,
)
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    OffloadingSpec,
    OffloadKey,
    OffloadPolicy,
)
from vllm.v1.request import Request

_EAGLE_SPEC_METHODS = frozenset({"eagle", "eagle3", "mtp", "deepseek_mtp"})


def resolve_eagle_group_ids(
    vllm_config: VllmConfig | None,
    kv_cache_config: KVCacheConfig | None,
) -> frozenset[int]:
    """Identify KV cache group indices belonging to EAGLE / MTP draft layers."""
    if vllm_config is None or kv_cache_config is None:
        return frozenset()
    spec_cfg = getattr(vllm_config, "speculative_config", None)
    if spec_cfg is None:
        return frozenset()

    use_eagle = False
    use_eagle_fn = getattr(spec_cfg, "use_eagle", None)
    if callable(use_eagle_fn):
        use_eagle = bool(use_eagle_fn())
    else:
        method = getattr(spec_cfg, "method", None)
        use_eagle = isinstance(method, str) and method.lower() in _EAGLE_SPEC_METHODS
    if not use_eagle:
        return frozenset()

    eagle_layers = set(getattr(kv_cache_config, "eagle_attn_layer_names", None) or ())
    group_ids: set[int] = set()
    for group_idx, group in enumerate(getattr(kv_cache_config, "kv_cache_groups", ())):
        layer_names = getattr(group, "layer_names", ()) or ()
        if eagle_layers and any(name in eagle_layers for name in layer_names):
            group_ids.add(group_idx)
        elif not eagle_layers and any(
            ("mtp" in name.lower() or "eagle" in name.lower() or "draft" in name.lower())
            for name in layer_names
        ):
            group_ids.add(group_idx)
    return frozenset(group_ids)


def storeable_num_chunks(
    group_config: Any,
    group_state: Any,
    num_offloadable_tokens: int,
    blocks_per_chunk: int,
    eagle_group_ids: frozenset[int] = frozenset(),
) -> int:
    """Offloaded chunks of *group_config* eligible for store at *num_offloadable_tokens*.

    The trailing chunk of an EAGLE/MTP draft group is volatile and has no
    stable KV state yet, so it must not be offered for store and the store
    cursor must not advance past it.
    """
    tokens_per_chunk = getattr(group_config, "tokens_per_chunk", None) or getattr(
        group_config, "offloaded_block_size"
    )
    num_chunks = num_offloadable_tokens // tokens_per_chunk
    if group_config.group_idx in eagle_group_ids or getattr(group_config, "is_eagle_group", False):
        num_chunks = max(0, num_chunks - 1)
    num_allocated_chunks = len(group_state.block_ids) // blocks_per_chunk
    num_keyed_chunks = len(group_state.offload_keys)
    return min(num_chunks, num_allocated_chunks, num_keyed_chunks)


def _apply_eagle_cursor_guard(req_status: Any, eagle_group_ids: frozenset[int]) -> None:
    """Attach consistent EAGLE volatile-tail bounds to *req_status* in place."""
    if not eagle_group_ids:
        return
    if hasattr(req_status, "storable_chunks"):
        def _storable_chunks(self_state, group_config, group_state, num_offloadable_tokens):
            return storeable_num_chunks(
                group_config=group_config,
                group_state=group_state,
                num_offloadable_tokens=num_offloadable_tokens,
                blocks_per_chunk=self_state.config.blocks_per_chunk,
                eagle_group_ids=eagle_group_ids,
            )

        try:
            req_status.storable_chunks = types.MethodType(_storable_chunks, req_status)
        except AttributeError:
            pass
    if hasattr(req_status, "advance_stored_idx"):
        def _advance_stored_idx(self_state, num_offloadable_tokens: int) -> None:
            blocks_per_chunk = getattr(self_state.config, "blocks_per_chunk", None) or getattr(
                self_state.config, "block_size_factor", 1
            )
            for group_config, group_state in zip(
                self_state.config.kv_group_configs, self_state.group_states
            ):
                bound = storeable_num_chunks(
                    group_config=group_config,
                    group_state=group_state,
                    num_offloadable_tokens=num_offloadable_tokens,
                    blocks_per_chunk=blocks_per_chunk,
                    eagle_group_ids=eagle_group_ids,
                )
                if hasattr(group_state, "next_stored_chunk_idx"):
                    group_state.next_stored_chunk_idx = max(
                        group_state.next_stored_chunk_idx, bound
                    )
                elif hasattr(group_state, "next_stored_block_idx"):
                    group_state.next_stored_block_idx = max(
                        group_state.next_stored_block_idx, bound
                    )

        try:
            req_status.advance_stored_idx = types.MethodType(_advance_stored_idx, req_status)
        except AttributeError:
            pass


class AscendOffloadingConnectorScheduler(OffloadingConnectorScheduler):
    """Ascend overrides on top of ``OffloadingConnectorScheduler``."""

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(spec, vllm_config, kv_cache_config)
        self._init_ascend_state(vllm_config, kv_cache_config)

    def _init_ascend_state(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ) -> frozenset[int]:
        self._eagle_group_ids = resolve_eagle_group_ids(vllm_config, kv_cache_config)
        # RequestOffloadState may use slots=True, so store per-group HBM hits here.
        self._per_group_local_tokens: dict[str, tuple[int, ...]] = {}
        return self._eagle_group_ids

    def _per_group_map(self) -> dict[str, tuple[int, ...]]:
        mapping = getattr(self, "_per_group_local_tokens", None)
        if mapping is None:
            mapping = {}
            self._per_group_local_tokens = mapping
        return mapping

    def _capture_per_group_local_tokens(self, request: Request) -> None:
        per_group = getattr(request, "local_computed_tokens_per_group", None)
        mapping = self._per_group_map()
        if per_group is not None:
            mapping[request.request_id] = tuple(per_group)
            request.local_computed_tokens_per_group = None
        else:
            mapping.pop(request.request_id, None)

    def _group_local_tokens(
        self,
        req_status: Any,
        group_idx: int,
    ) -> int:
        """GPU prefix length to start DDR lookup from for one KV-cache group.

        Prefers per-group HBM hits (hybrid joint lookup). Falls back to the
        scalar ``num_locally_computed_tokens`` when no per-group hits exist.
        """
        req_id = req_status.req.request_id
        per_group = self._per_group_map().get(req_id)
        if per_group is None:
            per_group = getattr(req_status.req, "local_computed_tokens_per_group", None)
        if per_group is not None and group_idx < len(per_group):
            return per_group[group_idx]
        return req_status.num_locally_computed_tokens

    @override
    def on_new_request(self, request: Request) -> None:
        super().on_new_request(request)
        if self._eagle_group_ids:
            req_status = self._req_status.get(request.request_id)
            if req_status is not None:
                _apply_eagle_cursor_guard(req_status, self._eagle_group_ids)

    @override
    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[int | None, bool]:
        self._capture_per_group_local_tokens(request)
        return super().get_num_new_matched_tokens(
            request, num_computed_tokens, *args, **kwargs
        )

    @override
    def request_finished(
        self,
        request: Request,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[bool, dict[str, Any] | None]:
        self._per_group_map().pop(request.request_id, None)
        return super().request_finished(request, *args, **kwargs)

    def _lookup_complete_chunks(
        self,
        req_status: Any,
        max_num_new_tokens: int | None = None,
        *,
        probe: Any = None,
    ):
        req_id = req_status.req.request_id
        has_per_group = req_id in self._per_group_map() or (
            getattr(req_status.req, "local_computed_tokens_per_group", None) is not None
        )
        if not has_per_group and not self._eagle_group_ids:
            if probe is not None:
                return super()._lookup_complete_chunks(
                    req_status, max_num_new_tokens, probe=probe
                )
            return super()._lookup_complete_chunks(req_status, max_num_new_tokens)

        use_probe = probe is not None
        num_computed_tokens = req_status.num_locally_computed_tokens
        max_hit_size_tokens: int = req_status.req.num_tokens
        if self._sliding_window_groups:
            max_hit_size_tokens -= 1
        if max_num_new_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens, num_computed_tokens + max_num_new_tokens
            )
        max_load_tokens = getattr(req_status, "max_load_tokens", None)
        if max_load_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens,
                num_computed_tokens + max_load_tokens,
            )
        if self._sliding_window_groups and self._mamba_align_size is not None:
            max_hit_size_tokens = round_down(
                max_hit_size_tokens, self._mamba_align_size
            )

        num_hit_tokens: int = 0
        defer_lookup = False
        lookup_groups = self._lookup_groups
        for state in req_status.group_states:
            if hasattr(state, "lookup_hit_end_chunk_idx"):
                state.lookup_hit_end_chunk_idx = 0

        full_attention_hit_boundary: int | None = None
        req_context = (
            req_status.make_req_context(probe.load_tier_filter)
            if use_probe
            else req_status.req_context
        )
        eagle_verified: set[int] = set()

        def _ret(val: int | None):
            return (val, full_attention_hit_boundary) if use_probe else val

        while lookup_groups:
            looked_up_sliding_window: bool = False
            full_attention_deferred = False
            looked_up_full_attention = False
            groups_iter = iter(lookup_groups)
            lookup_groups = ()
            for config_group_idx in groups_iter:
                group_config = self.config.kv_group_configs[config_group_idx]
                group_state = req_status.group_states[config_group_idx]
                tokens_per_chunk = group_config.tokens_per_chunk
                offload_keys = group_state.offload_keys

                is_eagle_group = group_config.group_idx in self._eagle_group_ids or getattr(
                    group_config, "is_eagle_group", False
                )
                is_eagle_unverified = is_eagle_group and config_group_idx not in eagle_verified

                max_hit_size_tokens = min(
                    max_hit_size_tokens, len(offload_keys) * tokens_per_chunk
                )
                if max_load_tokens is not None:
                    max_hit_size_tokens = round_down(
                        max_hit_size_tokens, tokens_per_chunk
                    )
                if max_hit_size_tokens - num_computed_tokens < tokens_per_chunk:
                    return _ret(0)

                sliding_window_size_in_chunks = group_config.sliding_window_size_in_chunks
                if (
                    use_probe
                    and sliding_window_size_in_chunks is not None
                    and not full_attention_hit_boundary
                    and not full_attention_deferred
                    and (
                        looked_up_full_attention
                        or not getattr(self, "_full_attention_groups", ())
                    )
                ):
                    full_attention_hit_boundary = (
                        max_hit_size_tokens
                        if getattr(self, "_full_attention_groups", ())
                        else 0
                    )

                query_max = max_hit_size_tokens
                if is_eagle_unverified and sliding_window_size_in_chunks is not None:
                    query_max = min(
                        max_hit_size_tokens + tokens_per_chunk,
                        len(offload_keys) * tokens_per_chunk,
                    )

                num_chunks = min(cdiv(query_max, tokens_per_chunk), len(offload_keys))
                group_start_tokens = self._group_local_tokens(
                    req_status, group_config.group_idx
                )
                start_chunk_idx = group_start_tokens // tokens_per_chunk
                sliced_keys = offload_keys[start_chunk_idx:num_chunks]

                num_hit_chunks: int | None
                if not sliced_keys:
                    # HBM already covers up to max_hit_size_tokens for this group.
                    num_hit_chunks = 0
                    if sliding_window_size_in_chunks is None:
                        looked_up_full_attention = True
                        if hasattr(group_state, "lookup_hit_end_chunk_idx"):
                            group_state.lookup_hit_end_chunk_idx = start_chunk_idx
                elif sliding_window_size_in_chunks is None:
                    looked_up_full_attention = True
                    if use_probe:
                        num_hit_chunks = self._maximal_prefix_lookup(
                            sliced_keys,
                            req_context,
                            req_status.req,
                            group_config,
                            start_chunk_idx,
                            probe=probe,
                        )
                        full_attention_deferred |= num_hit_chunks is None
                        if hasattr(group_state, "lookup_hit_end_chunk_idx"):
                            group_state.lookup_hit_end_chunk_idx = start_chunk_idx + (
                                num_hit_chunks or 0
                            )
                        if not full_attention_hit_boundary:
                            readable_end_chunk = (
                                start_chunk_idx + probe.num_readable_prefix_chunks
                            )
                            readable_tokens = min(
                                tokens_per_chunk * readable_end_chunk,
                                max_hit_size_tokens,
                            )
                            previous = probe.readable_full_attention_boundary
                            if previous is not None:
                                readable_tokens = min(previous, readable_tokens)
                            probe.readable_full_attention_boundary = readable_tokens
                    else:
                        num_hit_chunks = self._maximal_prefix_lookup(
                            sliced_keys, req_context
                        )
                elif (
                    use_probe
                    and hasattr(group_config, "cache_hit_first_chunk")
                    and (
                        anchor_chunk := group_config.cache_hit_first_chunk(
                            req_status.req.num_tokens
                        )
                    )
                    is not None
                ):
                    num_hit_chunks = self._anchored_window_lookup(
                        sliced_keys,
                        max(start_chunk_idx, anchor_chunk) - start_chunk_idx,
                        req_context,
                        probe=probe,
                    )
                else:
                    required_window = sliding_window_size_in_chunks
                    if is_eagle_unverified:
                        required_window += 1
                    if use_probe:
                        candidate_end = min(query_max, num_chunks * tokens_per_chunk)
                        initial_window = group_config.load_window_size_in_chunks(
                            candidate_end
                        )
                        assert initial_window is not None
                        if is_eagle_unverified:
                            initial_window = max(initial_window, required_window)
                        num_hit_chunks = self._sliding_window_lookup(
                            sliced_keys,
                            required_window,
                            req_context,
                            initial_window,
                            probe=probe,
                        )
                    else:
                        num_hit_chunks = self._sliding_window_lookup(
                            sliced_keys, required_window, req_context
                        )

                if num_hit_chunks is None:
                    defer_lookup = True
                elif num_hit_chunks == 0:
                    # A group covered by HBM up to group_start_tokens is not a
                    # miss unless its assembled prefix falls short of a new chunk.
                    max_hit_size_tokens = min(max_hit_size_tokens, group_start_tokens)
                else:
                    if is_eagle_unverified:
                        num_hit_chunks -= 1
                        eagle_verified.add(config_group_idx)
                    assembled = tokens_per_chunk * (start_chunk_idx + num_hit_chunks)
                    max_hit_size_tokens = min(max_hit_size_tokens, assembled)

                new_num_hit_tokens = max_hit_size_tokens - num_computed_tokens
                if new_num_hit_tokens < tokens_per_chunk:
                    return _ret(0)

                if new_num_hit_tokens < num_hit_tokens:
                    if not is_eagle_group:
                        eagle_verified.clear()
                    if defer_lookup:
                        defer_lookup = False
                        lookup_groups = self._lookup_groups
                    elif looked_up_sliding_window and not lookup_groups:
                        lookup_groups = self._sliding_window_groups

                looked_up_sliding_window |= sliding_window_size_in_chunks is not None
                num_hit_tokens = new_num_hit_tokens

        if defer_lookup:
            logger.debug(
                "Offloading manager delayed request %s as backend requested",
                req_id,
            )
            return _ret(None)

        if self._chunks_being_loaded:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                tokens_per_chunk = group_config.tokens_per_chunk
                if hasattr(group_config, "load_window_size_in_chunks"):
                    sliding_window_size_in_chunks = group_config.load_window_size_in_chunks(
                        num_computed_tokens + num_hit_tokens
                    )
                else:
                    sliding_window_size_in_chunks = group_config.sliding_window_size_in_chunks
                offload_keys = group_state.offload_keys
                num_chunks = cdiv(num_computed_tokens + num_hit_tokens, tokens_per_chunk)
                start_chunk_idx = (
                    self._group_local_tokens(req_status, group_config.group_idx)
                    // tokens_per_chunk
                )
                sliced_keys = offload_keys[start_chunk_idx:num_chunks]
                if sliding_window_size_in_chunks is not None:
                    sliced_keys = sliced_keys[-sliding_window_size_in_chunks:]
                if any(key in self._chunks_being_loaded for key in sliced_keys):
                    logger.debug(
                        "Delaying request %s since some of its chunks are already being loaded",
                        req_id,
                    )
                    return _ret(None)

        return _ret(num_hit_tokens)

    @override
    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        if hasattr(OffloadingConnectorScheduler, "_update_state_after_alloc"):
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return
        if request.request_id not in self._per_group_map() or num_external_tokens == 0:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return
        self._update_state_after_alloc_legacy(request, blocks, num_external_tokens)

    def _update_state_after_alloc_legacy(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        """Per-group HBM-aware load planning for ``proj/openpangu2-flash-910b4`` vLLM."""
        req_status = self._req_status[request.request_id]
        num_locally_computed_tokens = req_status.num_locally_computed_tokens
        num_cached_tokens = num_locally_computed_tokens + num_external_tokens
        partial_tail_boundary = getattr(req_status, "partial_tail_boundary", None)
        if partial_tail_boundary is not None:
            assert partial_tail_boundary == num_cached_tokens

        keys_to_load: list[OffloadKey] = []
        dst_block_ids: list[int] = []
        group_sizes: list[int] = []
        block_indices: list[int] = []

        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            group_blocks = blocks.blocks[group_config.group_idx]
            if hasattr(self, "_current_batch_allocated_block_ids"):
                self._current_batch_allocated_block_ids.update(
                    block.block_id for block in group_blocks if block.block_id != 0
                )

            tokens_per_block = group_config.tokens_per_block
            tokens_per_chunk = group_config.tokens_per_chunk
            offload_keys = group_state.offload_keys
            num_gpu_blocks = cdiv(num_cached_tokens, tokens_per_block)
            if len(group_blocks) < num_gpu_blocks:
                raise RuntimeError(
                    f"Request {request.request_id}: group "
                    f"{group_config.group_idx} has {len(group_blocks)} GPU "
                    f"blocks, need at least {num_gpu_blocks} for "
                    f"{num_cached_tokens} cached tokens"
                )

            group_local_tokens = self._group_local_tokens(
                req_status, group_config.group_idx
            )
            used_local_tokens = min(group_local_tokens, num_cached_tokens)
            first_fresh_gpu_block_idx = cdiv(used_local_tokens, tokens_per_block)

            load_start_gpu_block_idx = num_gpu_blocks
            for i in range(first_fresh_gpu_block_idx, num_gpu_blocks):
                block = group_blocks[i]
                if not block.is_null and block.block_hash is None:
                    load_start_gpu_block_idx = i
                    break

            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx
            if group_config.sliding_window_size_in_chunks is not None:
                max_pending = (
                    group_config.sliding_window_size_in_chunks
                    * self.config.blocks_per_chunk
                    + 1
                )
                if num_pending_gpu_blocks > max_pending:
                    raise RuntimeError(
                        f"Request {request.request_id}: group "
                        f"{group_config.group_idx} has {num_pending_gpu_blocks} "
                        f"pending GPU blocks, exceeds sliding-window limit {max_pending}"
                    )

            num_chunks = cdiv(num_cached_tokens, tokens_per_chunk)
            if num_pending_gpu_blocks:
                start_chunk_idx = load_start_gpu_block_idx // self.config.blocks_per_chunk
                end_chunk_idx = num_chunks - (partial_tail_boundary is not None)
                assert len(offload_keys) >= end_chunk_idx
                keys_to_load.extend(offload_keys[start_chunk_idx:end_chunk_idx])
                if partial_tail_boundary is not None:
                    keys_to_load.append(
                        self._make_boundary_key(
                            request, group_config.group_idx, partial_tail_boundary
                        )
                    )

            dst_block_ids.extend(
                block.block_id
                for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]
            )
            group_sizes.append(num_pending_gpu_blocks)
            block_indices.append(load_start_gpu_block_idx)

            if req_status.offloading_context.policy == OffloadPolicy.CHUNK_LEVEL:
                group_state.next_stored_chunk_idx = num_chunks

        src_spec = self.manager.prepare_load(keys_to_load, req_status.req_context)
        dst_spec = GPULoadStoreSpec(
            dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
        )

        load_job_id = self._generate_job_id()
        self._current_batch_load_jobs[load_job_id] = TransferJob(
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
        )
        assert not req_status.transfer_jobs
        req_status.transfer_jobs.add(load_job_id)
        self._jobs[load_job_id] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=set(keys_to_load),
            is_store=False,
        )
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys_to_load)
        req_status.partial_tail_boundary = None

    def _update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        if request.request_id not in self._per_group_map() or num_external_tokens == 0:
            super()._update_state_after_alloc(request, blocks, num_external_tokens)
            return

        req_status = self._req_status[request.request_id]
        num_locally_computed_tokens = req_status.num_locally_computed_tokens
        sync_load = request.request_id in self._current_batch_sync_loads
        num_cached_tokens = num_locally_computed_tokens + num_external_tokens
        partial_tail_boundary = req_status.partial_tail_boundary
        if partial_tail_boundary is not None:
            assert partial_tail_boundary == num_cached_tokens

        keys_to_load: list[OffloadKey] = []
        positions: list[int] = []
        req_status.load_key_ranges.clear()
        dst_block_ids: list[int] = []
        group_sizes: list[int] = []
        block_indices: list[int] = []

        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            group_blocks = blocks.blocks[group_config.group_idx]
            tokens_per_block = group_config.tokens_per_block
            tokens_per_chunk = group_config.tokens_per_chunk
            num_gpu_blocks = cdiv(num_cached_tokens, tokens_per_block)

            if len(group_blocks) < num_gpu_blocks:
                raise RuntimeError(
                    f"Request {request.request_id}: group "
                    f"{group_config.group_idx} has {len(group_blocks)} GPU "
                    f"blocks, need at least {num_gpu_blocks} for "
                    f"{num_cached_tokens} cached tokens"
                )

            group_local_tokens = self._group_local_tokens(
                req_status, group_config.group_idx
            )
            used_local_tokens = min(group_local_tokens, num_cached_tokens)
            first_fresh_gpu_block_idx = cdiv(used_local_tokens, tokens_per_block)

            load_start_gpu_block_idx = num_gpu_blocks
            for i in range(first_fresh_gpu_block_idx, num_gpu_blocks):
                block = group_blocks[i]
                if not block.is_null and (sync_load or block.block_hash is None):
                    load_start_gpu_block_idx = i
                    break

            anchor_chunk = group_config.cache_hit_first_chunk(request.num_tokens)
            if anchor_chunk is not None:
                anchor_block = anchor_chunk * tokens_per_chunk // tokens_per_block
                load_start_gpu_block_idx = min(
                    max(load_start_gpu_block_idx, anchor_block), num_gpu_blocks
                )

            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx
            if group_config.sliding_window_size_in_chunks is not None:
                max_pending = (
                    group_config.sliding_window_size_in_chunks
                    * self.config.blocks_per_chunk
                    + 1
                )
                if num_pending_gpu_blocks > max_pending:
                    raise RuntimeError(
                        f"Request {request.request_id}: group "
                        f"{group_config.group_idx} has {num_pending_gpu_blocks} "
                        f"pending GPU blocks, exceeds sliding-window limit {max_pending}"
                    )

            if num_pending_gpu_blocks:
                start_chunk_idx = load_start_gpu_block_idx // self.config.blocks_per_chunk
                group_keys_to_load, group_positions = self._group_load_keys(
                    req_status,
                    group_config,
                    group_state,
                    num_cached_tokens,
                    start_chunk_idx,
                )
                keys_to_load.extend(group_keys_to_load)
                positions.extend(group_positions)
                if issubclass(group_config.manager_cls, MambaManager):
                    req_status.load_key_ranges.extend(
                        (used_local_tokens, num_cached_tokens, key)
                        for key in group_keys_to_load
                    )
                else:
                    for chunk_idx, key in enumerate(
                        group_keys_to_load, start_chunk_idx
                    ):
                        range_start = max(
                            load_start_gpu_block_idx * tokens_per_block,
                            chunk_idx * tokens_per_chunk,
                        )
                        range_end = min(
                            num_cached_tokens, (chunk_idx + 1) * tokens_per_chunk
                        )
                        req_status.load_key_ranges.append((range_start, range_end, key))

            dst_block_ids.extend(
                block.block_id
                for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]
            )
            group_sizes.append(num_pending_gpu_blocks)
            block_indices.append(load_start_gpu_block_idx)

        for handler in self._store_handlers.values():
            handler.on_load_scheduled(req_status, num_cached_tokens)

        src_spec = self.manager.prepare_load(
            keys_to_load,
            positions,
            req_status.make_req_context(),
        )
        req_status.committed_plan = None
        dst_spec = GPULoadStoreSpec(
            dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
        )

        self._current_batch_write_candidate_block_ids.update(
            bid for bid in dst_block_ids if bid != 0
        )

        load_job_id = self._generate_job_id()
        self._current_batch_load_jobs[load_job_id] = TransferJob(
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
            sync=sync_load,
        )
        assert not req_status.transfer_jobs
        req_status.transfer_jobs.add(load_job_id)
        assert len(keys_to_load) == len(positions)
        loaded = dict(zip(keys_to_load, positions))
        self._job_statuses[load_job_id] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=loaded,
            is_store=False,
        )
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.update(keys_to_load)
