# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Cross-worker shared hugepage / mlock / prefault mmap region for Ascend KV offload."""

from __future__ import annotations

import errno
import mmap
import os
import time
from collections.abc import Callable

import numpy as np
import torch
from vllm.logger import logger

import vllm_ascend.envs as ascend_envs
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.host_register import (
    mlock_host,
    pin_host_mmap,
    unregister_host_mmap,
)

# MADV_POPULATE_WRITE was added in Linux 5.14 (value 23).
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_HUGEPAGE_DIR = "/dev/hugepages"
_SHM_DIR = "/dev/shm"


def _align_up(num_bytes: int, alignment: int) -> int:
    return ((num_bytes + alignment - 1) // alignment) * alignment


def _mounts_have_hugetlbfs(lines, path: str) -> bool:
    for line in lines:
        parts = line.split()
        if len(parts) >= 3 and parts[1] == path and parts[2] == "hugetlbfs":
            return True
    return False


def _hugetlbfs_mounted(path: str) -> bool:
    try:
        with open("/proc/mounts", encoding="utf-8") as f:
            return _mounts_have_hugetlbfs(lines=f, path=path)
    except OSError:
        return False


def _check_shm_free_space(needed_bytes: int, path: str = _SHM_DIR) -> None:
    if not hasattr(os, "statvfs"):
        return
    st = os.statvfs(path)
    free_bytes = st.f_bavail * st.f_frsize
    if free_bytes < needed_bytes:
        raise RuntimeError(
            f"Not enough space in {path}: need {needed_bytes} bytes, have {free_bytes} bytes"
        )


def _wait_for_file_size(fd: int, expected_size: int, timeout: float = 30.0) -> None:
    """Spin-wait until the file reaches expected_size (creator truncated it)."""
    deadline = time.monotonic() + timeout
    while True:
        if os.fstat(fd).st_size >= expected_size:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out waiting for mmap file to reach {expected_size} bytes"
            )
        time.sleep(0.005)


def _madvise_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    mmap_obj.madvise(_MADV_POPULATE_WRITE, offset, length)


def _fallback_populate_write(mmap_obj: mmap.mmap, offset: int, length: int) -> None:
    # Touch one byte per page via read-modify-write so existing bytes written by
    # peer workers are preserved on kernels without MADV_POPULATE_WRITE.
    arr = np.frombuffer(mmap_obj, dtype=np.uint8)
    arr[offset : offset + length : mmap.PAGESIZE] |= 0


def _get_populate_write_fn(
    mmap_obj: mmap.mmap,
) -> Callable[[mmap.mmap, int, int], None]:
    """Select the pre-faulting method once for this mmap."""
    if not hasattr(mmap_obj, "madvise"):
        return _fallback_populate_write
    try:
        _madvise_populate_write(mmap_obj, 0, mmap.PAGESIZE)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
        logger.warning(
            "MADV_POPULATE_WRITE is not supported; falling back to per-page "
            "writes for mmap pre-population. Startup may be slower."
        )
        return _fallback_populate_write
    return _madvise_populate_write


def _mlock_host_tensor(tensor: torch.Tensor) -> bool:
    """Lock a /dev/shm mapping in RAM so HostRegister / DMA pages stay resident.

    Hugepages are already non-swappable; callers skip this path when
    ``VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE`` is enabled.
    """
    try:
        if mlock_host(int(tensor.data_ptr()), int(tensor.nbytes)):
            logger.info("mmap mlock succeeded for %s bytes", tensor.nbytes)
            return True
        logger.warning("mmap mlock failed for %s bytes", tensor.nbytes)
    except Exception as exc:
        logger.warning("mmap mlock failed: %s", exc)
    return False


class NPUSharedOffloadRegion:
    """Single mmap-backed memory region shared across all workers on a host.

    Workers coordinate via ``O_CREAT | O_EXCL`` on the backing file: the winner
    truncates the file to ``mmap_size`` and owns unlink on cleanup; joiners wait
    until the file reaches ``mmap_size`` before mapping.

    Backing directory:
      - ``/dev/hugepages/vllm_offload_{engine_id}.mmap`` when
        ``VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE`` is enabled (aligned to
        ``VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE_SIZE``, default 2 MiB; skips mlock).
      - ``/dev/shm/vllm_offload_{engine_id}.mmap`` otherwise (with ``mlock``).

    Accepts both vLLM's ``(engine_id, num_chunks, rank, kv_bytes_per_chunk,
    cpu_page_size)`` signature and ``(instance_id, num_blocks, rank,
    kv_bytes_per_block, cpu_page_size)`` aliases.
    """

    BLOCK_SIZE_ALIGNMENT: int = mmap.PAGESIZE

    def __init__(
        self,
        engine_id: str | None = None,
        num_chunks: int | None = None,
        rank: int | None = None,
        kv_bytes_per_chunk: int | None = None,
        cpu_page_size: int = 0,
        *,
        instance_id: str | None = None,
        num_blocks: int | None = None,
        kv_bytes_per_block: int | None = None,
        mmap_dir_override: str | None = None,
    ) -> None:
        resolved_id = engine_id if engine_id is not None else instance_id
        resolved_blocks = num_chunks if num_chunks is not None else num_blocks
        resolved_row_bytes = (
            kv_bytes_per_chunk if kv_bytes_per_chunk is not None else kv_bytes_per_block
        )
        if resolved_id is None or resolved_blocks is None or resolved_row_bytes is None:
            raise ValueError(
                "NPUSharedOffloadRegion requires (engine_id/instance_id, "
                "num_chunks/num_blocks, kv_bytes_per_chunk/kv_bytes_per_block)"
            )

        self.page_size = mmap.PAGESIZE
        if resolved_row_bytes % self.page_size != 0:
            raise ValueError(
                f"kv_bytes_per_chunk ({resolved_row_bytes}) must be a multiple of "
                f"page size ({self.page_size})"
            )

        self.num_blocks = int(resolved_blocks)
        self.num_chunks = self.num_blocks
        self._row_stride = int(resolved_row_bytes)
        self.total_size_bytes = self.num_blocks * self._row_stride
        self.hugepage_size = int(ascend_envs.VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE_SIZE)
        self._hugepage = bool(ascend_envs.VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE)

        if mmap_dir_override is not None:
            mmap_dir = mmap_dir_override
            self.mmap_size = (
                _align_up(self.total_size_bytes, self.hugepage_size)
                if self._hugepage
                else self.total_size_bytes
            )
        elif self._hugepage:
            if not _hugetlbfs_mounted(_HUGEPAGE_DIR):
                raise RuntimeError(
                    f"VLLM_ASCEND_KV_OFFLOAD_HUGEPAGE is enabled but {_HUGEPAGE_DIR} "
                    "is not a hugetlbfs mount."
                )
            mmap_dir = _HUGEPAGE_DIR
            self.mmap_size = _align_up(self.total_size_bytes, self.hugepage_size)
        else:
            mmap_dir = _SHM_DIR
            self.mmap_size = self.total_size_bytes

        self.mmap_path = os.path.join(mmap_dir, f"vllm_offload_{resolved_id}.mmap")
        self._creator = False
        self.rank = rank
        if rank is not None:
            self._worker_offset = rank * cpu_page_size
            self._worker_area_end = (rank + 1) * cpu_page_size
        else:
            self._worker_offset = 0
            self._worker_area_end = self._row_stride

        self.fd: int | None = None
        self._open_mmap_file(skip_shm_space_check=mmap_dir_override is not None)

        if hasattr(mmap, "MAP_SHARED"):
            self.mmap_obj: mmap.mmap | None = mmap.mmap(
                self.fd,
                self.mmap_size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        else:
            self.mmap_obj = mmap.mmap(self.fd, self.mmap_size)

        self._prefault_mmap(
            rank=rank,
            cpu_page_size=cpu_page_size,
            num_blocks=self.num_blocks,
        )

        self._base: torch.Tensor | None = torch.frombuffer(
            memoryview(self.mmap_obj), dtype=torch.int8
        )
        self._views: list[torch.Tensor] = []
        self._canonical_offset = 0
        self.is_pinned: bool = False
        self._register_ptr: int | None = None
        self.is_mlocked: bool = False

        if self._hugepage:
            logger.info(
                "skip mmap mlock: hugepages are already non-swappable (%s bytes)",
                self._base.nbytes,
            )
        else:
            self.is_mlocked = _mlock_host_tensor(self._base)

    def pin_memory(self, device_id: int = 0) -> bool:
        """Pin the backing mmap tensor via ``aclrtHostRegisterV2(PINNED)``."""
        if self.is_pinned:
            return True
        if self._base is None:
            return False
        if not ascend_envs.VLLM_ASCEND_KV_OFFLOAD_PIN_HOST_MMAP:
            return False
        try:
            pin_host_mmap(self._base, device_id=device_id)
            self.is_pinned = True
            self._register_ptr = int(self._base.data_ptr())
            logger.info(
                "Pinned shared offload mmap (%d bytes, hugepage=%s, device=%d)",
                self._base.nbytes,
                self._hugepage,
                device_id,
            )
            return True
        except Exception as exc:
            logger.warning(
                "Failed to pin shared offload mmap via ACL HostRegisterV2 (%s); "
                "continuing with unpinned mmap",
                exc,
            )
            return False

    def create_next_worker_view(self, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view ``(num_blocks, tensor_page_size)`` for this worker."""
        if self.rank is None:
            raise RuntimeError("create_next_worker_view requires rank to be set")
        if self._base is None:
            raise RuntimeError("Shared offload region has been cleaned up")
        new_offset = self._worker_offset + tensor_page_size
        if new_offset > self._worker_area_end:
            raise ValueError(
                f"Worker offset {new_offset} exceeds worker area end "
                f"{self._worker_area_end} (overflowed by "
                f"{new_offset - self._worker_area_end} bytes)"
            )
        worker_layer_view = torch.as_strided(
            self._base,
            size=(self.num_blocks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=self._worker_offset,
        )
        self._worker_offset = new_offset
        self._views.append(worker_layer_view)
        return worker_layer_view

    # Alias compatible with older vLLM SharedOffloadRegion callers.
    create_next_view = create_next_worker_view

    def create_next_canonical_view(self, tensor_page_size: int) -> torch.Tensor:
        """Allocate a strided int8 view shared by all workers (canonical layout)."""
        if self._base is None:
            raise RuntimeError("Shared offload region has been cleaned up")
        new_offset = self._canonical_offset + tensor_page_size
        if new_offset > self._row_stride:
            raise ValueError(
                f"Canonical offset {new_offset} exceeds row stride {self._row_stride}"
            )
        view = torch.as_strided(
            self._base,
            size=(self.num_blocks, tensor_page_size),
            stride=(self._row_stride, 1),
            storage_offset=self._canonical_offset,
        )
        self._canonical_offset = new_offset
        self._views.append(view)
        return view

    def create_kv_memoryview(self) -> memoryview:
        """Return a zero-copy memoryview over ``(num_blocks, row_stride)``."""
        if self._base is None:
            raise RuntimeError("Shared offload region has been cleaned up")
        kv_tensor = self._base[: self.total_size_bytes].view(
            self.num_blocks, self._row_stride
        )
        np_arr = kv_tensor.numpy()
        if np_arr.ctypes.data != self._base.data_ptr():
            raise RuntimeError(
                "view()/numpy() created a copy instead of sharing the mmap buffer"
            )
        return memoryview(np_arr)

    def cleanup(self) -> None:
        if self.is_pinned and self._register_ptr:
            try:
                ret = unregister_host_mmap(self._base, cpu_ptr=self._register_ptr)
                if ret != 0:
                    logger.warning(
                        "unregister_host_mmap failed for rank=%s (code=%s)",
                        self.rank,
                        ret,
                    )
            except Exception:
                logger.warning("unregister_host_mmap failed", exc_info=True)
            self.is_pinned = False
            self._register_ptr = None

        if self._views is not None:
            self._views.clear()
        self._base = None

        if self.mmap_obj is not None:
            try:
                self.mmap_obj.close()
            except Exception:
                logger.warning("Failed to close mmap_obj", exc_info=True)
            self.mmap_obj = None

        if self.fd is not None:
            try:
                os.close(self.fd)
            except Exception:
                logger.warning("Failed to close fd %s", self.fd, exc_info=True)
            self.fd = None

        if self._creator and getattr(self, "mmap_path", None):
            try:
                os.unlink(self.mmap_path)
                logger.info("Removed mmap file %s", self.mmap_path)
            except Exception:
                logger.warning("Failed to unlink path %s", self.mmap_path, exc_info=True)
            self._creator = False

    def _prefault_mmap(self, rank: int | None, cpu_page_size: int, num_blocks: int) -> None:
        if ascend_envs.VLLM_ASCEND_DISABLE_KV_OFFLOAD_MMAP_PREWRITE:
            return
        assert self.mmap_obj is not None
        populate_write_fn = _get_populate_write_fn(self.mmap_obj)
        if rank is not None and cpu_page_size > 0:
            worker_offset = rank * cpu_page_size
            t0 = time.perf_counter()
            page_size = self.page_size
            for block in range(num_blocks):
                raw_offset = block * self._row_stride + worker_offset
                aligned_offset = (raw_offset // page_size) * page_size
                end = raw_offset + cpu_page_size
                aligned_length = end - aligned_offset
                populate_write_fn(self.mmap_obj, aligned_offset, aligned_length)
            logger.info(
                "mmap prefault worker slots: %d blocks in %.3f s",
                num_blocks,
                time.perf_counter() - t0,
            )
        else:
            t0 = time.perf_counter()
            populate_write_fn(self.mmap_obj, 0, self.mmap_size)
            logger.info("mmap prefault entire region: %.3f s", time.perf_counter() - t0)

    def _open_mmap_file(self, *, skip_shm_space_check: bool = False) -> None:
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY
        try:
            self.fd = os.open(self.mmap_path, flags, 0o600)
        except FileExistsError:
            open_flags = os.O_RDWR
            if hasattr(os, "O_BINARY"):
                open_flags |= os.O_BINARY
            self.fd = os.open(self.mmap_path, open_flags, 0o600)
            try:
                _wait_for_file_size(self.fd, self.mmap_size)
            except (OSError, TimeoutError):
                os.close(self.fd)
                self.fd = None
                raise
            logger.info("Opened existing mmap file %s", self.mmap_path)
        else:
            try:
                if not self._hugepage and not skip_shm_space_check:
                    _check_shm_free_space(self.mmap_size)
                os.ftruncate(self.fd, self.mmap_size)
            except (RuntimeError, OSError):
                os.close(self.fd)
                self.fd = None
                try:
                    os.unlink(self.mmap_path)
                except OSError:
                    pass
                raise
            self._creator = True
            logger.info(
                "Created mmap file %s (%.2f GB, hugepage=%s, page=%d, mmap_size=%d)",
                self.mmap_path,
                self.mmap_size / 1e9,
                self._hugepage,
                self.hugepage_size,
                self.mmap_size,
            )
