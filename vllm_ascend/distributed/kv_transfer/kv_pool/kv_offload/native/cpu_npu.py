# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend worker for vLLM's native CPU KV-cache offloading."""

from __future__ import annotations

import socket
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from vllm.distributed.parallel_state import get_tp_group, get_world_group
from vllm.logger import logger
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.gpu_worker import compute_sub_block_ptrs
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

import vllm_ascend.envs as ascend_envs
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.sharded_load import (
    ShardedLoadExecutor,
    ShardedPlan,
    ShardMeta,
    device_footprint_bytes,
)

# Direction codes shared with csrc/torch_binding.cpp::swap_blocks_batch.
DIRECTION_H2D = 0
DIRECTION_D2H = 1

# One all-gather of the sharded load, in MiB. The staging buffers and the
# scatter workspace scale with this and come out of the KV cache budget.
_SHARDED_CHUNK_MB = 32
# Load jobs with fewer CPU blocks than this, summed over KV groups, stay on the
# plain load: below it the TTFT gain is not measurable.
_SHARDED_MIN_BLOCKS = 48
# Device bytes to reserve for the group's communicator (inherits HCCL_BUFFSIZE).
_SHARDED_COMM_RESERVE_MB = 240
# Slack asked for on top of the sharded load's memory before it is allocated.
_STAGING_HEADROOM = 1.5


def _alloc_failed_exceptions() -> tuple[type[BaseException], ...]:
    npu_mod = getattr(torch, "npu", None)
    oom_cls = getattr(npu_mod, "OutOfMemoryError", RuntimeError) if npu_mod is not None else RuntimeError
    return (RuntimeError, MemoryError, oom_cls)


def _has_swap_blocks_batch() -> bool:
    ops = getattr(torch, "ops", None)
    ascend_ops = getattr(ops, "_C_ascend", None) if ops is not None else None
    return getattr(ascend_ops, "swap_blocks_batch", None) is not None


def _free_device_bytes(device: torch.device) -> int | None:
    """Free bytes on ``device``, or None when the runtime cannot tell."""
    try:
        free, _total = torch.npu.mem_get_info(device.index or 0)
        return int(free)
    except (AttributeError, RuntimeError) as exc:
        logger.warning(
            "kv_offload sharded load: cannot read free NPU memory (%s); skipping the staging check",
            exc,
        )
        return None


def sharded_load_reserved_bytes(tp_size: int) -> int:
    """Device bytes to take out of the KV cache budget for the sharded load.

    It is built after the KV cache; without this its memory would come out of
    the (1 - gpu_memory_utilization) margin that runtime activations need.
    """
    if not ascend_envs.VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD or tp_size <= 1:
        return 0
    return device_footprint_bytes(
        _SHARDED_CHUNK_MB << 20,
        tp_size,
        _SHARDED_COMM_RESERVE_MB << 20,
    )


def _sharded_hccl_options(group_name: str):
    """Options for one of the sharded load's process groups.

    The communicator's scratch is left alone: it inherits HCCL_BUFFSIZE like
    every other group. AI_CPU expansion (mode 2) keeps the load's all-gather off
    the AIV vector cores while overlapping with prefill forward.
    """
    import torch_npu

    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {
        "group_name": group_name,
        "hccl_op_expansion_mode": 2,
    }
    return options


def _make_sharded_load(replicated: bool, device: torch.device) -> ShardedLoadExecutor | None:
    """Build the sharded load executor, or return None to keep the plain load.

    Every rank runs this while building its worker, and it creates HCCL groups,
    so all ranks must take the same branch: local refusals are agreed on with
    all_reduce(MIN) first, because a rank that skips new_group hangs the rest.

    Gates that make the group useless (env off, TP size 1) return before any
    collective: building the domain would pay HCCL's device footprint for nothing.
    """
    if not ascend_envs.VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD:
        return None
    tp = get_tp_group()
    if tp.world_size <= 1:
        return None
    world = get_world_group()
    me = dist.get_rank()
    members: list = [None] * world.world_size
    dist.all_gather_object(
        members,
        (tuple(tp.ranks), socket.gethostname()),
        group=world.cpu_group,
    )
    reasons = []
    if not replicated:
        reasons.append("KV layout is not replicated")
    if not _has_swap_blocks_batch():
        reasons.append("swap_blocks_batch extension missing")
    if any(members[r][1] != members[me][1] for r in tp.ranks):
        # Each host has its own CPU pool; across hosts the all-gather would
        # move over the network what every rank can copy from its own pool.
        reasons.append("TP group spans hosts")
    need = sharded_load_reserved_bytes(tp.world_size)
    free = _free_device_bytes(device)
    if free is not None and free < need * _STAGING_HEADROOM:
        reasons.append(
            "sharded load needs %d MiB plus %.1fx slack but only %d MiB is free"
            % (need >> 20, _STAGING_HEADROOM, free >> 20)
        )
    ok = torch.tensor([0 if reasons else 1], dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=world.cpu_group)
    if int(ok.item()) == 0:
        logger.warning(
            "kv_offload sharded load: OFF (%s)",
            "; ".join(reasons) or "refused on another rank",
        )
        return None

    return _create_sharded_executor(tp=tp, world=world, members=members, device=device, need=need)


def _create_sharded_executor(tp, world, members, device, need) -> ShardedLoadExecutor | None:
    def allgather(out, inp):
        return dist.all_gather_into_tensor(out, inp, group=shard_group, async_op=True)

    shard_group = None
    shard_group_name = None
    for ranks in sorted({m[0] for m in members}):
        name = "kv_offload_sharded_load_%d" % ranks[0]
        group = dist.new_group(
            list(ranks),
            backend="hccl",
            pg_options=_sharded_hccl_options(name),
        )
        if ranks == tuple(tp.ranks):
            shard_group, shard_group_name = group, name

    executor = ShardedLoadExecutor(
        rank=tp.rank_in_group,
        world=tp.world_size,
        chunk_bytes=_SHARDED_CHUNK_MB << 20,
        min_blocks=_SHARDED_MIN_BLOCKS,
        device=device,
        allgather_async=allgather,
    )
    allocated = torch.tensor([1], dtype=torch.int32)
    try:
        executor.allocate()
    except _alloc_failed_exceptions() as exc:
        logger.warning(
            "kv_offload sharded load: staging of %d MiB did not fit (%s)",
            need >> 20,
            exc,
        )
        allocated[0] = 0
    dist.all_reduce(allocated, op=dist.ReduceOp.MIN, group=world.cpu_group)
    if int(allocated.item()) == 0:
        logger.warning(
            "kv_offload sharded load: OFF (staging did not fit on every rank); the plain load is used",
        )
        return None
    executor.probe()
    comm = "unavailable"
    try:
        comm = shard_group._get_backend(device).get_hccl_comm_name(dist.get_rank())
    except Exception as exc:  # noqa: BLE001
        comm = "unavailable(%s)" % type(exc).__name__
    logger.info(
        "kv_offload sharded load: ON tp=%d rank=%d chunk=%dMB min_blocks=%d group=%s comm=%s",
        executor.world,
        executor.rank,
        _SHARDED_CHUNK_MB,
        executor.min_blocks,
        shard_group_name,
        comm,
    )
    return executor


@dataclass
class Transfer:
    job_id: int
    stream: torch.npu.Stream
    start_event: torch.npu.Event
    end_event: torch.npu.Event
    num_bytes: int
    batch_src: torch.Tensor
    batch_dst: torch.Tensor
    batch_sizes: torch.Tensor
    shard_keepalive: list[torch.Tensor] | None = None


def _new_descriptor_buffers(
    num_copy_ops: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pin_memory = is_pin_memory_available()
    return (
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
        torch.empty(num_copy_ops, dtype=torch.int64, pin_memory=pin_memory),
    )


def _get_worker_view_factory(
    mmap_region: SharedOffloadRegion,
) -> Callable[[int], torch.Tensor]:
    create_view = getattr(mmap_region, "create_next_worker_view", None)
    if create_view is None:
        create_view = mmap_region.create_next_view  # type: ignore[attr-defined]
    return create_view


class SingleDirectionNPUOffloadingHandler:
    """Transfer blocks in one direction using an ordered NPU DMA stream."""

    def __init__(
        self,
        npu_tensors: list[torch.Tensor],
        cpu_tensors: list[torch.Tensor],
        blocks_per_chunk: int,
        kv_cache_groups_data_refs: list[list[CanonicalKVCacheRef]],
        npu_to_cpu: bool,
        sharded_executor: ShardedLoadExecutor | None = None,
    ) -> None:
        assert len(npu_tensors) == len(cpu_tensors)
        assert npu_tensors

        for npu_tensor, cpu_tensor in zip(npu_tensors, cpu_tensors):
            assert npu_tensor.dtype == torch.int8
            assert npu_tensor.ndim == 2
            assert npu_tensor.device.type == "npu"
            assert cpu_tensor.dtype == torch.int8
            assert cpu_tensor.ndim == 2
            assert cpu_tensor.device.type == "cpu"
            assert cpu_tensor.shape[1] == npu_tensor.shape[1] * blocks_per_chunk

        # Each direction owns its list containers. Clearing one handler during
        # shutdown must not release tensors still used by the other direction.
        self.src_tensors = list(npu_tensors if npu_to_cpu else cpu_tensors)
        self.dst_tensors = list(cpu_tensors if npu_to_cpu else npu_tensors)
        self.npu_to_cpu = npu_to_cpu
        self.kv_cache_groups_data_refs = kv_cache_groups_data_refs
        self.src_blocks_per_chunk = 1 if npu_to_cpu else blocks_per_chunk
        self.dst_blocks_per_chunk = blocks_per_chunk if npu_to_cpu else 1
        self.direction = DIRECTION_D2H if npu_to_cpu else DIRECTION_H2D
        self._sharded_executor = None if npu_to_cpu else sharded_executor
        self.enable_sharded_load = self._sharded_executor is not None
        self._shard_refusal_logged = False

        self._transfer_events: dict[int, torch.npu.Event] = {}
        self._transfers: deque[Transfer] = deque()
        self._stream_pool: list[torch.npu.Stream] = []
        self._event_pool: list[torch.npu.Event] = []
        self._buffer_pool: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def _plan_sharded(
        self,
        job_id: int,
        num_src_blocks: int,
        src_ptrs: np.ndarray,
        op_sizes: np.ndarray,
        shard_meta: ShardMeta,
    ) -> ShardedPlan | None:
        """Sharded plan for one load job, or None to use the plain load.

        Every rank sees the same job and takes the same branch here; a rank
        that went plain while the others shard would hang their all-gather.
        """
        assert self._sharded_executor is not None
        if num_src_blocks < self._sharded_executor.min_blocks:
            return None
        why: list[str] = []
        plan = self._sharded_executor.plan(
            shard_meta.tensor_idx,
            op_sizes,
            shard_meta.cpu_block,
            shard_meta.npu_block,
            src_ptrs,
            why,
        )
        if plan is None and not self._shard_refusal_logged:
            self._shard_refusal_logged = True
            logger.warning(
                "kv_offload sharded load: job=%s uses the plain load (%s); later refusals are not logged",
                job_id,
                "; ".join(why) or "nothing to shard",
            )
        return plan

    def _h2d(self, srcs: np.ndarray, dsts: np.ndarray, sizes: np.ndarray) -> None:
        torch.ops._C_ascend.swap_blocks_batch(
            torch.from_numpy(np.ascontiguousarray(srcs, dtype=np.int64)),
            torch.from_numpy(np.ascontiguousarray(dsts, dtype=np.int64)),
            torch.from_numpy(np.ascontiguousarray(sizes, dtype=np.int64)),
            DIRECTION_H2D,
        )

    def transfer_async(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        assert isinstance(src_spec, BlockIDsLoadStoreSpec)
        assert isinstance(dst_spec, BlockIDsLoadStoreSpec)

        src_blocks = src_spec.block_ids
        dst_blocks = dst_spec.block_ids
        assert src_blocks.ndim == 1
        assert dst_blocks.ndim == 1

        npu_spec = src_spec if self.npu_to_cpu else dst_spec
        assert isinstance(npu_spec, GPULoadStoreSpec)
        group_sizes = npu_spec.group_sizes
        block_indices = npu_spec.block_indices
        assert len(group_sizes) == len(self.kv_cache_groups_data_refs)
        assert len(block_indices) == len(self.kv_cache_groups_data_refs)

        num_copy_ops = sum(
            group_size * len(group_data_refs)
            for group_size, group_data_refs in zip(group_sizes, self.kv_cache_groups_data_refs)
        )
        batch_src, batch_dst, batch_sizes = (
            self._buffer_pool.pop() if self._buffer_pool else _new_descriptor_buffers(num_copy_ops)
        )
        if batch_src.numel() < num_copy_ops:
            batch_src, batch_dst, batch_sizes = _new_descriptor_buffers(num_copy_ops)

        src = batch_src[:num_copy_ops]
        dst = batch_dst[:num_copy_ops]
        sizes = batch_sizes[:num_copy_ops]
        all_src = src.numpy()
        all_dst = dst.numpy()
        all_sizes = sizes.numpy()
        shard_meta = (
            ShardMeta(
                np.empty(num_copy_ops, dtype=np.int64),
                np.empty(num_copy_ops, dtype=np.int64),
                np.empty(num_copy_ops, dtype=np.int64),
            )
            if self.enable_sharded_load
            else None
        )

        src_offset = 0
        dst_offset = 0
        op_idx = 0
        num_transfer_bytes = 0
        for group_size, block_idx, group_data_refs in zip(
            group_sizes,
            block_indices,
            self.kv_cache_groups_data_refs,
        ):
            if group_size == 0:
                continue

            src_blocks_to_skip = block_idx % self.src_blocks_per_chunk
            dst_blocks_to_skip = block_idx % self.dst_blocks_per_chunk
            src_logical_block_count = group_size + src_blocks_to_skip
            dst_logical_block_count = group_size + dst_blocks_to_skip

            src_block_count = cdiv(src_logical_block_count, self.src_blocks_per_chunk)
            dst_block_count = cdiv(dst_logical_block_count, self.dst_blocks_per_chunk)
            src_end_offset = src_offset + src_block_count
            dst_end_offset = dst_offset + dst_block_count
            assert src_end_offset <= len(src_blocks)
            assert dst_end_offset <= len(dst_blocks)

            group_src = src_blocks[src_offset:src_end_offset]
            group_dst = dst_blocks[dst_offset:dst_end_offset]
            if shard_meta is not None:
                src_subs = np.arange(
                    src_blocks_to_skip,
                    src_blocks_to_skip + group_size,
                    dtype=np.int64,
                )
                dst_subs = np.arange(
                    dst_blocks_to_skip,
                    dst_blocks_to_skip + group_size,
                    dtype=np.int64,
                )
                group_cpu_blocks = np.asarray(group_src, dtype=np.int64)[src_subs // self.src_blocks_per_chunk]
                group_npu_blocks = np.asarray(group_dst, dtype=np.int64)[dst_subs // self.dst_blocks_per_chunk]
            for data_ref in group_data_refs:
                tensor_idx = data_ref.tensor_idx
                end_idx = op_idx + group_size
                compute_sub_block_ptrs(
                    group_src,
                    self.src_blocks_per_chunk,
                    all_src[op_idx:end_idx],
                    self.src_tensors[tensor_idx],
                    skip_count=src_blocks_to_skip,
                )
                compute_sub_block_ptrs(
                    group_dst,
                    self.dst_blocks_per_chunk,
                    all_dst[op_idx:end_idx],
                    self.dst_tensors[tensor_idx],
                    skip_count=dst_blocks_to_skip,
                )
                all_sizes[op_idx:end_idx] = data_ref.page_size_bytes
                if shard_meta is not None:
                    shard_meta.tensor_idx[op_idx:end_idx] = int(tensor_idx)
                    shard_meta.cpu_block[op_idx:end_idx] = group_cpu_blocks
                    shard_meta.npu_block[op_idx:end_idx] = group_npu_blocks
                num_transfer_bytes += group_size * data_ref.page_size_bytes
                op_idx = end_idx

            src_offset = src_end_offset
            dst_offset = dst_end_offset

        assert src_offset == len(src_blocks)
        assert dst_offset == len(dst_blocks)
        assert op_idx == num_copy_ops

        shard_plan = None
        if shard_meta is not None and num_copy_ops > 0:
            shard_plan = self._plan_sharded(
                job_id,
                len(src_blocks),
                all_src,
                all_sizes,
                shard_meta,
            )

        stream = self._stream_pool.pop() if self._stream_pool else torch.npu.Stream()
        start_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)
        end_event = self._event_pool.pop() if self._event_pool else torch.npu.Event(enable_timing=True)

        if self.npu_to_cpu:
            # KV writes happen on the model stream. D2H must not observe a
            # partially written block.
            stream.wait_stream(torch.npu.current_stream())
        if self._transfers:
            stream.wait_event(self._transfers[-1].end_event)

        shard_keepalive = None
        with torch.npu.stream(stream):
            start_event.record(stream)
            if num_copy_ops > 0:
                if shard_plan is not None:
                    assert self._sharded_executor is not None
                    assert shard_meta is not None
                    shard_keepalive = self._sharded_executor.run(
                        shard_plan,
                        all_src,
                        shard_meta.npu_block,
                        self.dst_tensors,
                        self._h2d,
                    )
                else:
                    torch.ops._C_ascend.swap_blocks_batch(
                        src,
                        dst,
                        sizes,
                        self.direction,
                    )
            end_event.record(stream)

        self._transfer_events[job_id] = end_event
        self._transfers.append(
            Transfer(
                job_id=job_id,
                stream=stream,
                start_event=start_event,
                end_event=end_event,
                num_bytes=num_transfer_bytes,
                batch_src=batch_src,
                batch_dst=batch_dst,
                batch_sizes=batch_sizes,
                shard_keepalive=shard_keepalive,
            )
        )
        return True

    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        while self._transfers and self._transfers[0].end_event.query():
            transfer = self._transfers.popleft()
            transfer_time = transfer.start_event.elapsed_time(transfer.end_event) * 1e-3
            results.append(
                TransferResult(
                    job_id=transfer.job_id,
                    success=True,
                    transfer_size=transfer.num_bytes,
                    transfer_time=transfer_time,
                )
            )
            self._stream_pool.append(transfer.stream)
            self._event_pool.extend((transfer.end_event, transfer.start_event))
            self._buffer_pool.append(
                (
                    transfer.batch_src,
                    transfer.batch_dst,
                    transfer.batch_sizes,
                )
            )
            del self._transfer_events[transfer.job_id]
        return results

    def wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            event = self._transfer_events.get(job_id)
            if event is not None:
                event.synchronize()

    def shutdown(self) -> None:
        while self._transfers:
            self._transfers.popleft().end_event.synchronize()
        self._transfer_events.clear()
        self._stream_pool.clear()
        self._event_pool.clear()
        self._buffer_pool.clear()
        self.src_tensors = []
        self.dst_tensors = []


class NPUOffloadingWorker(OffloadingWorker):
    """Native CPU offloading worker backed by Ascend batched DMA."""

    def __init__(
        self,
        kv_caches: CanonicalKVCaches,
        blocks_per_chunk: int,
        num_cpu_blocks: int,
        mmap_region: SharedOffloadRegion | None = None,
        replicated_layout: bool = False,
    ) -> None:
        self._mmap_region = mmap_region
        pin_memory = is_pin_memory_available()
        logger.info("Allocating %d CPU tensors...", len(kv_caches.tensors))

        npu_tensors: list[torch.Tensor] = []
        cpu_tensors: list[torch.Tensor] = []
        try:
            if mmap_region is not None and hasattr(mmap_region, "pin_memory"):
                device_idx = (
                    int(kv_caches.tensors[0].tensor.device.index or 0)
                    if kv_caches.tensors
                    else 0
                )
                mmap_region.pin_memory(device_id=device_idx)
            create_worker_view = _get_worker_view_factory(mmap_region) if mmap_region is not None else None
            for kv_cache_tensor in kv_caches.tensors:
                npu_page_size_bytes = kv_cache_tensor.page_size_bytes
                npu_tensor = kv_cache_tensor.tensor
                if npu_tensor.dtype != torch.int8 or npu_tensor.ndim != 2:
                    raise ValueError(
                        "Canonical NPU KV cache tensors must be two-dimensional "
                        f"int8 views, got shape={tuple(npu_tensor.shape)}, "
                        f"dtype={npu_tensor.dtype}"
                    )
                if npu_tensor.shape[1] != npu_page_size_bytes:
                    raise ValueError(
                        "Canonical NPU KV cache page size mismatch: "
                        f"shape[1]={npu_tensor.shape[1]}, "
                        f"page_size_bytes={npu_page_size_bytes}"
                    )
                cpu_page_size_bytes = npu_page_size_bytes * blocks_per_chunk

                if create_worker_view is not None:
                    cpu_tensor = create_worker_view(cpu_page_size_bytes)
                else:
                    start_time = time.monotonic()
                    cpu_tensor = torch.zeros(
                        (num_cpu_blocks, cpu_page_size_bytes),
                        dtype=torch.int8,
                        device="cpu",
                        pin_memory=pin_memory,
                    )
                    logger.debug(
                        "Allocated pinned CPU tensor %d x %d (%.2f GB): %.3f s",
                        num_cpu_blocks,
                        cpu_page_size_bytes,
                        num_cpu_blocks * cpu_page_size_bytes / 1e9,
                        time.monotonic() - start_time,
                    )

                npu_tensors.append(npu_tensor)
                cpu_tensors.append(cpu_tensor)

            self._store_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=True,
            )
            sharded_executor = (
                _make_sharded_load(replicated_layout, npu_tensors[0].device) if npu_tensors else None
            )
            self._load_handler = SingleDirectionNPUOffloadingHandler(
                npu_tensors=npu_tensors,
                cpu_tensors=cpu_tensors,
                blocks_per_chunk=blocks_per_chunk,
                kv_cache_groups_data_refs=kv_caches.group_data_refs,
                npu_to_cpu=False,
                sharded_executor=sharded_executor,
            )
        except Exception:
            # Construction failed before worker ownership became visible to
            # the connector. Drop any handler-owned tensor views before
            # closing the mapping, otherwise mmap.close() can fail with an
            # exported-buffer error and leave a stale shm file behind.
            for handler_name in ("_store_handler", "_load_handler"):
                handler = getattr(self, handler_name, None)
                if handler is not None:
                    handler.shutdown()
            if mmap_region is not None:
                mmap_region.cleanup()
                self._mmap_region = None
            raise

    def submit_store(
        self,
        job_id: int,
        src_spec: GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
    ) -> bool:
        return self._store_handler.transfer_async(job_id, src_spec, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        dst_spec: GPULoadStoreSpec,
    ) -> bool:
        return self._load_handler.transfer_async(job_id, src_spec, dst_spec)

    def get_finished(self) -> list[TransferResult]:
        return self._store_handler.get_finished() + self._load_handler.get_finished()

    def wait(self, job_ids: set[int]) -> None:
        self._store_handler.wait(job_ids)
        self._load_handler.wait(job_ids)

    def shutdown(self) -> None:
        try:
            self._store_handler.shutdown()
        finally:
            try:
                self._load_handler.shutdown()
            finally:
                # Drop all mmap-backed tensor views before closing the mapping.
                if self._mmap_region is not None:
                    self._mmap_region.cleanup()
                    self._mmap_region = None
