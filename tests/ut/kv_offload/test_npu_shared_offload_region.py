# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for NPUSharedOffloadRegion and host_register."""

from __future__ import annotations

import mmap
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.host_register as host_reg_mod
import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu_shared_offload_region as region_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.npu_shared_offload_region import (
    NPUSharedOffloadRegion,
    _align_up,
    _mounts_have_hugetlbfs,
)


def test_align_up_and_hugetlbfs_mount_detection() -> None:
    assert _align_up(1, 2 << 20) == 2 << 20
    assert _align_up(2 << 20, 2 << 20) == 2 << 20
    assert _align_up((2 << 20) + 4096, 2 << 20) == 4 << 20

    mounts = [
        "tmpfs /dev/shm tmpfs rw,nosuid,nodev 0 0\n",
        "hugetlbfs /dev/hugepages hugetlbfs rw,relatime,pagesize=2M 0 0\n",
    ]
    assert _mounts_have_hugetlbfs(mounts, "/dev/hugepages") is True
    assert _mounts_have_hugetlbfs(mounts, "/dev/shm") is False
    assert _mounts_have_hugetlbfs(mounts, "/mnt/other") is False


def test_region_rejects_unaligned_row_and_unmounted_hugepages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="multiple of page size"):
        NPUSharedOffloadRegion(
            engine_id="bad-align",
            num_chunks=2,
            rank=0,
            kv_bytes_per_chunk=mmap.PAGESIZE + 1,
            cpu_page_size=mmap.PAGESIZE,
        )

    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE", "1")
    monkeypatch.setattr(region_mod, "_hugetlbfs_mounted", lambda _p: False)
    with pytest.raises(RuntimeError, match="not a hugetlbfs mount"):
        NPUSharedOffloadRegion(
            engine_id="no-hp",
            num_chunks=2,
            rank=0,
            kv_bytes_per_chunk=mmap.PAGESIZE,
            cpu_page_size=mmap.PAGESIZE,
        )


def test_shared_region_creator_joiner_views_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two workers sharing one mmap file see each other's writes with zero copy,
    and only the creator unlinks the backing file on cleanup."""
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE", "0")
    mlock_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        region_mod,
        "mlock_host",
        lambda ptr, size: mlock_calls.append((ptr, size)) or True,
    )

    page = mmap.PAGESIZE
    num_chunks = 3
    cpu_page_size = page
    kv_bytes_per_chunk = page * 2  # 2 ranks

    with tempfile.TemporaryDirectory() as tmpdir:
        r0 = NPUSharedOffloadRegion(
            engine_id="test-shared",
            num_chunks=num_chunks,
            rank=0,
            kv_bytes_per_chunk=kv_bytes_per_chunk,
            cpu_page_size=cpu_page_size,
            mmap_dir_override=tmpdir,
        )
        r1 = NPUSharedOffloadRegion(
            engine_id="test-shared",
            num_chunks=num_chunks,
            rank=1,
            kv_bytes_per_chunk=kv_bytes_per_chunk,
            cpu_page_size=cpu_page_size,
            mmap_dir_override=tmpdir,
        )
        try:
            assert r0._creator is True
            assert r1._creator is False
            assert r0.mmap_path == r1.mmap_path
            assert os.path.exists(r0.mmap_path)
            assert len(mlock_calls) == 2
            assert r0.is_mlocked is True

            v0 = r0.create_next_worker_view(page // 2)
            v1 = r1.create_next_worker_view(page // 2)
            assert v0.shape == (num_chunks, page // 2)
            assert v0.stride() == (kv_bytes_per_chunk, 1)
            assert v1.storage_offset() == page

            # Write via rank 0 worker view; verify visibility through rank 1 canonical view
            # and zero-copy kv memoryview.
            v0[1, :4] = torch.tensor([11, 22, 33, 44], dtype=torch.int8)
            canon1 = r1.create_next_canonical_view(page // 2)
            assert canon1[1, :4].tolist() == [11, 22, 33, 44]

            mv = r1.create_kv_memoryview()
            assert mv.shape == (num_chunks, kv_bytes_per_chunk)
            assert [mv[1, i] for i in range(4)] == [11, 22, 33, 44]
            mv.release()

            # Overflow check on worker area.
            with pytest.raises(ValueError, match="exceeds worker area end"):
                r0.create_next_worker_view(page)
            del v0, v1, canon1
        finally:
            r1.cleanup()
            # Joiner cleanup must NOT unlink the backing file.
            assert os.path.exists(r0.mmap_path)
            path = r0.mmap_path
            r0.cleanup()
            assert not os.path.exists(path)


def test_hugepage_mode_aligns_size_and_skips_mlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hp_size = mmap.PAGESIZE * 4
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE", "1")
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE_SIZE", str(hp_size))

    mlock_mock = MagicMock(return_value=True)
    monkeypatch.setattr(region_mod, "mlock_host", mlock_mock)

    with tempfile.TemporaryDirectory() as tmpdir:
        region = NPUSharedOffloadRegion(
            engine_id="test-hp",
            num_chunks=2,
            rank=None,
            kv_bytes_per_chunk=mmap.PAGESIZE,
            cpu_page_size=mmap.PAGESIZE,
            mmap_dir_override=tmpdir,
        )
        try:
            assert region._hugepage is True
            assert region.total_size_bytes == mmap.PAGESIZE * 2
            assert region.mmap_size == hp_size
            assert os.path.getsize(region.mmap_path) == hp_size
            mlock_mock.assert_not_called()
            # Zero-copy memoryview slices to total_size_bytes, not padded mmap_size.
            mv = region.create_kv_memoryview()
            assert mv.shape == (2, mmap.PAGESIZE)
            mv.release()
        finally:
            region.cleanup()


def test_pin_memory_and_cleanup_unregisters_before_closing_mmap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE", "0")
    monkeypatch.setenv("VLLM_ASCEND_KV_OFFLOAD_PIN_HOST_MMAP", "1")
    monkeypatch.setattr(region_mod, "mlock_host", lambda _p, _s: True)

    events: list[str] = []
    monkeypatch.setattr(
        region_mod,
        "pin_host_mmap",
        lambda tensor, device_id=0: events.append(f"pin:{device_id}:{tensor.nbytes}"),
    )
    monkeypatch.setattr(
        region_mod,
        "unregister_host_mmap",
        lambda tensor=None, cpu_ptr=0: events.append(f"unreg:{bool(cpu_ptr)}") or 0,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        region = NPUSharedOffloadRegion(
            engine_id="test-pin",
            num_chunks=1,
            rank=0,
            kv_bytes_per_chunk=mmap.PAGESIZE,
            cpu_page_size=mmap.PAGESIZE,
            mmap_dir_override=tmpdir,
        )
        assert region.pin_memory(device_id=2) is True
        assert region.is_pinned is True
        # Idempotent second call.
        assert region.pin_memory(device_id=2) is True
        assert events == [f"pin:2:{mmap.PAGESIZE}"]

        region.cleanup()
        assert region.is_pinned is False
        assert events == [f"pin:2:{mmap.PAGESIZE}", "unreg:True"]


def test_host_register_prefers_native_c_ascend_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t = torch.zeros(mmap.PAGESIZE, dtype=torch.int8)
    reg_mock = MagicMock()
    unreg_mock = MagicMock()

    def fake_op(name: str):
        if name == "register_pinned_host_mmap":
            return reg_mock
        if name == "unregister_pinned_host_mmap":
            return unreg_mock
        return None

    monkeypatch.setattr(host_reg_mod, "_ascend_op", fake_op)
    monkeypatch.setattr(host_reg_mod, "_ensure_npu_acl_context", lambda: None)

    host_reg_mod.pin_host_mmap(t, device_id=0)
    reg_mock.assert_called_once_with(t)

    assert host_reg_mod.unregister_host_mmap(t) == 0
    unreg_mock.assert_called_once_with(t)

    with pytest.raises(TypeError, match="torch.Tensor"):
        host_reg_mod.pin_host_mmap("not-a-tensor")  # type: ignore[arg-type]
