# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for TP-sharded DDR -> NPU KV cache load (ShardedLoadExecutor)."""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.cpu_npu as cpu_npu_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.sharded_load import (
    ShardedLoadExecutor,
    device_footprint_bytes,
    plan_sharded_load,
    scatter_rows,
    staging_bytes,
)


def test_plan_sharded_load_guards_and_validation() -> None:
    assert plan_sharded_load([], [], [], [], [], world=4, chunk_bytes=4096) is None
    assert plan_sharded_load([0], [16], [0], [0], [100], world=1, chunk_bytes=4096) is None

    with pytest.raises(ValueError, match="same length"):
        plan_sharded_load([0, 0], [16], [0, 1], [0, 1], [100, 116], world=2, chunk_bytes=4096)


def test_plan_sharded_load_deduplicates_identical_writes_and_rejects_conflicts() -> None:
    # Identical duplicate descriptor (e.g. shared KV cache layers) is deduplicated.
    plan = plan_sharded_load(
        tensor_idx=[0, 0, 0],
        page_size=[16, 16, 16],
        cpu_block=[0, 0, 1],
        npu_block=[2, 2, 3],
        src_ptr=[1000, 1000, 2000],
        world=2,
        chunk_bytes=4096,
    )
    assert plan is not None
    assert len(plan.chunks) == 1
    assert plan.chunks[0].pieces[0].num_slots == 1

    # Conflicting sources for the same (tensor, npu_block) row are refused.
    why: list[str] = []
    assert (
        plan_sharded_load(
            tensor_idx=[0, 0],
            page_size=[16, 16],
            cpu_block=[0, 1],
            npu_block=[2, 2],
            src_ptr=[1000, 2000],
            world=2,
            chunk_bytes=4096,
            why=why,
        )
        is None
    )
    assert any("different sources" in msg for msg in why)


def test_plan_sharded_load_rejects_oversized_page() -> None:
    why: list[str] = []
    assert (
        plan_sharded_load(
            tensor_idx=[0],
            page_size=[1024],
            cpu_block=[0],
            npu_block=[0],
            src_ptr=[1000],
            world=4,
            chunk_bytes=2048,  # per_rank = 512 < 1024
            why=why,
        )
        is None
    )
    assert any("larger than one rank's share" in msg for msg in why)


@pytest.mark.parametrize("page_sizes", [(16, 32), (10, 14)])
def test_sharded_load_executor_end_to_end_cpu_simulation(page_sizes: tuple[int, int]) -> None:
    """Simulate TP=4 ranks running sharded load across multiple tensors, mixed page sizes,
    and multiple chunks, verifying byte-exact match against a plain full copy."""
    world = 4
    num_cpu_blocks = 13
    num_npu_blocks = 16
    p0, p1 = page_sizes

    rng = np.random.default_rng(42)
    cpu_t0 = torch.from_numpy(rng.integers(-128, 128, size=(num_cpu_blocks, p0), dtype=np.int8))
    cpu_t1 = torch.from_numpy(rng.integers(-128, 128, size=(num_cpu_blocks, p1), dtype=np.int8))
    cpu_tensors = [cpu_t0, cpu_t1]

    # Unbalanced CPU block ownership (some ranks own more blocks than others).
    cpu_blocks = np.array([0, 1, 2, 4, 5, 8, 9, 12, 3, 6, 7], dtype=np.int64)
    npu_blocks = np.array([15, 2, 11, 0, 7, 4, 13, 1, 9, 5, 3], dtype=np.int64)

    tensor_idx_list, page_size_list, cpu_blk_list, npu_blk_list, src_ptr_list = [], [], [], [], []
    for t_idx, p_sz in ((0, p0), (1, p1)):
        base = cpu_tensors[t_idx].data_ptr()
        stride = cpu_tensors[t_idx].stride(0)
        for cb, nb in zip(cpu_blocks, npu_blocks):
            tensor_idx_list.append(t_idx)
            page_size_list.append(p_sz)
            cpu_blk_list.append(int(cb))
            npu_blk_list.append(int(nb))
            src_ptr_list.append(base + int(cb) * stride)

    # Small chunk_bytes forces multiple chunks and pipelined slot reuse.
    chunk_bytes = max(p0, p1) * world * 2
    plan = plan_sharded_load(
        tensor_idx_list,
        page_size_list,
        cpu_blk_list,
        npu_blk_list,
        src_ptr_list,
        world=world,
        chunk_bytes=chunk_bytes,
    )
    assert plan is not None
    assert len(plan.chunks) >= 2

    # Simulated collective: collect send slices from all ranks per chunk, then scatter on wait().
    class _FakeWork:
        def __init__(self, fn):
            self._fn = fn

        def wait(self):
            self._fn()

    # Run all ranks in lock-step over chunks via a shared rendezvous buffer.
    send_by_chunk: dict[int, dict[int, torch.Tensor]] = {}

    def make_allgather(rank: int):
        call_idx = {"k": 0}

        def allgather_async(out: torch.Tensor, inp: torch.Tensor):
            k = call_idx["k"]
            call_idx["k"] += 1
            send_by_chunk.setdefault(k, {})[rank] = inp.clone()

            def _finish():
                gathered = torch.cat([send_by_chunk[k][r] for r in range(world)], dim=0)
                out.copy_(gathered)

            return _FakeWork(_finish)

        return allgather_async

    def cpu_h2d(srcs: np.ndarray, dsts: np.ndarray, sizes: np.ndarray) -> None:
        for s, d, sz in zip(srcs.tolist(), dsts.tolist(), sizes.tolist()):
            ctypes.memmove(d, s, sz)

    # Pre-populate all ranks' send buffers by issuing chunk H2D + allgather first,
    # then run full executor on each rank. To keep the test single-threaded, run
    # two passes: pass 1 gathers every rank's send data; pass 2 runs full executor.
    executors = [
        ShardedLoadExecutor(
            rank=r,
            world=world,
            chunk_bytes=chunk_bytes,
            min_blocks=1,
            device=torch.device("cpu"),
            allgather_async=make_allgather(r),
        )
        for r in range(world)
    ]
    for ex in executors:
        ex.allocate()

    # Pass 1: record each rank's H2D send payload for every chunk.
    for r, ex in enumerate(executors):
        for k, chunk in enumerate(plan.chunks):
            buf = torch.empty(chunk.send_bytes, dtype=torch.int8)
            base = buf.data_ptr()
            srcs, dsts, sizes = [], [], []
            for pc in chunk.pieces:
                m = pc.num_slots
                srcs.append(np.asarray(src_ptr_list, dtype=np.int64)[pc.slot_desc[r]])
                dsts.append(base + pc.send_offset + np.arange(m, dtype=np.int64) * pc.page_size)
                sizes.append(np.full(m, pc.page_size, dtype=np.int64))
            cpu_h2d(np.concatenate(srcs), np.concatenate(dsts), np.concatenate(sizes))
            send_by_chunk.setdefault(k, {})[r] = buf

    # Expected reference NPU tensors from plain copy.
    expected = [
        torch.full((num_npu_blocks, p0), -7, dtype=torch.int8),
        torch.full((num_npu_blocks, p1), -7, dtype=torch.int8),
    ]
    for cb, nb in zip(cpu_blocks, npu_blocks):
        expected[0][nb] = cpu_t0[cb]
        expected[1][nb] = cpu_t1[cb]

    # Pass 2: execute ShardedLoadExecutor.run for every rank and verify outputs.
    for r, ex in enumerate(executors):
        npu_tensors = [
            torch.full((num_npu_blocks, p0), -7, dtype=torch.int8),
            torch.full((num_npu_blocks, p1), -7, dtype=torch.int8),
        ]
        keepalive = ex.run(plan, src_ptr_list, npu_blk_list, npu_tensors, cpu_h2d)
        assert len(keepalive) == 2
        torch.testing.assert_close(npu_tensors[0], expected[0])
        torch.testing.assert_close(npu_tensors[1], expected[1])


def test_scatter_rows_partial_page_and_alignment() -> None:
    dst = torch.zeros((4, 12), dtype=torch.int8)
    region = torch.arange(2 * 2 * 8, dtype=torch.int8).view(2, 2, 8)
    idx = torch.tensor([[0, 2], [1, 3]], dtype=torch.int64)
    scatter_rows(dst, idx, region, page=8)
    torch.testing.assert_close(dst[0, :8], region[0, 0])
    torch.testing.assert_close(dst[2, :8], region[0, 1])
    torch.testing.assert_close(dst[1, :8], region[1, 0])
    torch.testing.assert_close(dst[3, :8], region[1, 1])
    assert torch.all(dst[:, 8:] == 0)


def test_sharded_load_reserved_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", "1")
    chunk = cpu_npu_mod._SHARDED_CHUNK_MB
    hccl = cpu_npu_mod._SHARDED_COMM_RESERVE_MB
    expected_tp16 = device_footprint_bytes(chunk << 20, 16, hccl << 20)
    assert cpu_npu_mod.sharded_load_reserved_bytes(16) == expected_tp16
    assert staging_bytes(chunk << 20, 16) == ((chunk // 16) * 2 * 17) << 20
    assert cpu_npu_mod.sharded_load_reserved_bytes(16) == 340 << 20
    assert cpu_npu_mod.sharded_load_reserved_bytes(1) == 0

    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", "0")
    assert cpu_npu_mod.sharded_load_reserved_bytes(16) == 0


def _patch_shard_groups(monkeypatch: pytest.MonkeyPatch, *, hosts=("h", "h"), reduced: int = 1):
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", "1")
    monkeypatch.setattr(
        cpu_npu_mod,
        "get_world_group",
        lambda: SimpleNamespace(world_size=2, cpu_group="cpu_group"),
    )
    monkeypatch.setattr(
        cpu_npu_mod,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0, 1], world_size=2, rank_in_group=1),
    )
    monkeypatch.setattr(cpu_npu_mod, "_has_swap_blocks_batch", lambda: True)
    monkeypatch.setattr(cpu_npu_mod, "_free_device_bytes", lambda device: 8 << 30)
    fake = MagicMock()
    fake.get_rank.return_value = 1

    def gather(out, obj, group):
        assert obj == ((0, 1), cpu_npu_mod.socket.gethostname())
        for r in range(2):
            out[r] = ((0, 1), hosts[r])

    def all_reduce(tensor, op, group):
        tensor[0] = min(int(tensor[0]), reduced)

    fake.all_gather_object.side_effect = gather
    fake.all_reduce.side_effect = all_reduce
    monkeypatch.setattr(cpu_npu_mod, "dist", fake)
    return fake


@pytest.mark.parametrize("value", [None, "0"])
def test_make_sharded_load_off_by_default(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", raising=False)
    else:
        monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", value)
    fake = MagicMock()
    monkeypatch.setattr(cpu_npu_mod, "dist", fake)
    assert cpu_npu_mod._make_sharded_load(True, torch.device("cpu")) is None
    fake.all_gather_object.assert_not_called()


def test_make_sharded_load_skips_tp1_without_collectives(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _patch_shard_groups(monkeypatch)
    monkeypatch.setattr(
        cpu_npu_mod,
        "get_tp_group",
        lambda: SimpleNamespace(ranks=[0], world_size=1, rank_in_group=0),
    )
    assert cpu_npu_mod._make_sharded_load(True, torch.device("cpu")) is None
    fake.all_gather_object.assert_not_called()
    fake.all_reduce.assert_not_called()
    fake.new_group.assert_not_called()


@pytest.mark.parametrize(
    ("replicated", "hosts", "reduced", "has_ext", "reason"),
    [
        (False, ("h", "h"), 1, True, "KV layout is not replicated"),
        (True, ("a", "b"), 1, True, "TP group spans hosts"),
        (True, ("h", "h"), 0, True, "refused on another rank"),
        (True, ("h", "h"), 1, False, "swap_blocks_batch extension missing"),
    ],
)
def test_make_sharded_load_refusals_create_no_group(
    monkeypatch: pytest.MonkeyPatch,
    replicated: bool,
    hosts: tuple[str, str],
    reduced: int,
    has_ext: bool,
    reason: str,
) -> None:
    fake = _patch_shard_groups(monkeypatch, hosts=hosts, reduced=reduced)
    monkeypatch.setattr(cpu_npu_mod, "_has_swap_blocks_batch", lambda: has_ext)
    with patch.object(cpu_npu_mod, "_sharded_hccl_options", return_value="opts"), patch.object(
        cpu_npu_mod, "logger"
    ) as log:
        assert cpu_npu_mod._make_sharded_load(replicated, torch.device("cpu")) is None
    fake.all_reduce.assert_called_once()
    fake.new_group.assert_not_called()
    assert reason in log.warning.call_args.args[1]


def test_make_sharded_load_refuses_when_memory_tight(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _patch_shard_groups(monkeypatch)
    need = cpu_npu_mod.sharded_load_reserved_bytes(2)
    monkeypatch.setattr(cpu_npu_mod, "_free_device_bytes", lambda device: int(need * 1.4))
    with patch.object(cpu_npu_mod, "logger") as log:
        assert cpu_npu_mod._make_sharded_load(True, torch.device("cpu")) is None
    fake.new_group.assert_not_called()
    assert "sharded load needs" in log.warning.call_args.args[1]


def test_make_sharded_load_builds_group_and_warms_up(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _patch_shard_groups(monkeypatch)
    fake.new_group.return_value = "shard_group"
    with patch.object(cpu_npu_mod, "_sharded_hccl_options", return_value="opts"), patch.object(
        cpu_npu_mod, "ShardedLoadExecutor"
    ) as executor_cls, patch.object(cpu_npu_mod, "logger"):
        executor = cpu_npu_mod._make_sharded_load(True, torch.device("cpu"))

    fake.new_group.assert_called_once_with([0, 1], backend="hccl", pg_options="opts")
    kwargs = executor_cls.call_args.kwargs
    assert (kwargs["rank"], kwargs["world"], kwargs["chunk_bytes"], kwargs["min_blocks"]) == (
        1,
        2,
        cpu_npu_mod._SHARDED_CHUNK_MB << 20,
        cpu_npu_mod._SHARDED_MIN_BLOCKS,
    )
    assert executor is executor_cls.return_value
    executor.allocate.assert_called_once()
    executor.probe.assert_called_once()
    kwargs["allgather_async"]("out", "inp")
    fake.all_gather_into_tensor.assert_called_once_with("out", "inp", group="shard_group", async_op=True)


@pytest.mark.parametrize("exc_cls", [RuntimeError, MemoryError])
def test_make_sharded_load_falls_back_on_allocation_failure(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[Exception],
) -> None:
    fake = _patch_shard_groups(monkeypatch)
    fake.all_reduce.side_effect = lambda tensor, op, group: None

    with patch.object(cpu_npu_mod, "_sharded_hccl_options", return_value="opts"), patch.object(
        cpu_npu_mod, "ShardedLoadExecutor"
    ) as executor_cls, patch.object(cpu_npu_mod, "logger"):
        executor_cls.return_value.allocate.side_effect = exc_cls("npu oom")
        assert cpu_npu_mod._make_sharded_load(True, torch.device("cpu")) is None
    executor_cls.return_value.probe.assert_not_called()


def test_sharded_hccl_options_sets_ai_cpu_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    class Options:
        hccl_config = None

    fake_torch_npu = SimpleNamespace(
        _C=SimpleNamespace(
            _distributed_c10d=SimpleNamespace(ProcessGroupHCCL=SimpleNamespace(Options=Options))
        )
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    assert cpu_npu_mod._sharded_hccl_options("g").hccl_config == {
        "group_name": "g",
        "hccl_op_expansion_mode": 2,
    }


def test_handler_only_enables_sharded_load_on_load_direction() -> None:
    npu = SimpleNamespace(dtype=torch.int8, ndim=2, device=SimpleNamespace(type="npu"), shape=(4, 8))
    cpu = SimpleNamespace(dtype=torch.int8, ndim=2, device=SimpleNamespace(type="cpu"), shape=(4, 8))
    executor = MagicMock()
    store_handler = cpu_npu_mod.SingleDirectionNPUOffloadingHandler(
        npu_tensors=[npu],  # type: ignore[list-item]
        cpu_tensors=[cpu],  # type: ignore[list-item]
        blocks_per_chunk=1,
        kv_cache_groups_data_refs=[],
        npu_to_cpu=True,
        sharded_executor=executor,
    )
    load_handler = cpu_npu_mod.SingleDirectionNPUOffloadingHandler(
        npu_tensors=[npu],  # type: ignore[list-item]
        cpu_tensors=[cpu],  # type: ignore[list-item]
        blocks_per_chunk=1,
        kv_cache_groups_data_refs=[],
        npu_to_cpu=False,
        sharded_executor=executor,
    )
    assert store_handler._sharded_executor is None
    assert store_handler.enable_sharded_load is False
    assert load_handler._sharded_executor is executor
    assert load_handler.enable_sharded_load is True


def test_kv_offload_reserved_bytes_in_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.worker.worker import _kv_offload_reserved_bytes

    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_SHARDED_LOAD", "1")
    expected = cpu_npu_mod.sharded_load_reserved_bytes(8)
    assert expected > 0

    cfg_none = SimpleNamespace(
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
    )
    assert _kv_offload_reserved_bytes(cfg_none) == 0

    cfg_direct = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector="OffloadingConnector", kv_connector_extra_config={}),
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
    )
    assert _kv_offload_reserved_bytes(cfg_direct) == expected

    cfg_multi = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="MultiConnector",
            kv_connector_extra_config={"connectors": [{"kv_connector": "AscendOffloadingConnector"}]},
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
    )
    assert _kv_offload_reserved_bytes(cfg_multi) == expected

    cfg_other = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnectorV1", kv_connector_extra_config={}),
        parallel_config=SimpleNamespace(tensor_parallel_size=8),
    )
    assert _kv_offload_reserved_bytes(cfg_other) == 0
