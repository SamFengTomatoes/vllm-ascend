# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Host-memory mlock and ACL HostRegister wrappers for shared mmap KV pools."""

from __future__ import annotations

import ctypes
import functools
from ctypes import c_int, c_size_t, c_uint64, c_void_p

import torch
from vllm.logger import logger

# ACL_HOST_REG_PINNED flag value in CANN aclrtHostRegisterV2 (PINNED only, no MAPPED).
_ACL_HOST_REG_PINNED = 1


def _ascend_op(name: str):
    ops = getattr(torch, "ops", None)
    ascend_ops = getattr(ops, "_C_ascend", None) if ops is not None else None
    return getattr(ascend_ops, name, None)


@functools.lru_cache(maxsize=1)
def _load_libc_mlock():
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.mlock
        fn.argtypes = [c_void_p, c_size_t]
        fn.restype = c_int
        return fn
    except Exception:
        return None


@functools.lru_cache(maxsize=1)
def _load_ascendcl():
    for lib_name in ("libascendcl.so",):
        try:
            lib = ctypes.CDLL(lib_name)
            reg = getattr(lib, "aclrtHostRegisterV2", None)
            unreg = getattr(lib, "aclrtHostUnregister", None)
            set_dev = getattr(lib, "aclrtSetDevice", None)
            get_dev = getattr(lib, "aclrtGetDevice", None)
            if reg is None or unreg is None:
                continue
            reg.argtypes = [c_void_p, c_uint64, c_uint64]
            reg.restype = c_int
            unreg.argtypes = [c_void_p]
            unreg.restype = c_int
            if set_dev is not None:
                set_dev.argtypes = [c_int]
                set_dev.restype = c_int
            if get_dev is not None:
                get_dev.argtypes = [ctypes.POINTER(c_int)]
                get_dev.restype = c_int
            return (reg, unreg, set_dev, get_dev)
        except OSError:
            continue
    return None


def mlock_host(ptr: int, size: int) -> bool:
    """Lock a host virtual address range in RAM so DMA pages stay resident.

    Returns True on success, False otherwise (never raises; mlock is a
    performance hint and hugepages are already non-swappable).
    """
    if ptr <= 0 or size <= 0:
        return False

    mlock_fn = _load_libc_mlock()
    if mlock_fn is None:
        return False
    ret = mlock_fn(c_void_p(int(ptr)), c_size_t(int(size)))
    if ret != 0:
        err = ctypes.get_errno()
        logger.warning("libc mlock(%#x, %d) failed with errno=%d", ptr, size, err)
        return False
    return True


def _ensure_npu_acl_context() -> None:
    """Force torch_npu to initialize the ACL runtime/context before HostRegister."""
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is not None:
        torch.zeros((1, 1), device="npu")


def pin_host_mmap(host_tensor: torch.Tensor, device_id: int = 0) -> None:
    """Register an existing CPU mmap tensor via ``aclrtHostRegisterV2(PINNED)``.

    Prefers vllm-ascend's native ``torch.ops._C_ascend.register_pinned_host_mmap``
    binding, with a ctypes fallback to ``libascendcl.so``. Keeps the CPU pointer
    for H2D/D2H async DMA without creating a device VA alias.
    """
    if not isinstance(host_tensor, torch.Tensor):
        raise TypeError("host_tensor must be a torch.Tensor")
    if host_tensor.device.type != "cpu":
        raise ValueError("host_tensor must be a CPU tensor")

    ptr = int(host_tensor.data_ptr())
    nbytes = int(host_tensor.nbytes)
    if ptr == 0 or nbytes == 0:
        raise ValueError("host_tensor must be non-empty")

    _ensure_npu_acl_context()

    native_op = _ascend_op("register_pinned_host_mmap")
    if native_op is not None:
        native_op(host_tensor)
        return

    acl = _load_ascendcl()
    if acl is None:
        raise RuntimeError(
            "Neither _C_ascend.register_pinned_host_mmap nor libascendcl.so aclrtHostRegisterV2 is available"
        )
    reg_fn, unreg_fn, set_dev_fn, get_dev_fn = acl
    prev_dev = c_int(-1)
    if get_dev_fn is not None and get_dev_fn(ctypes.byref(prev_dev)) != 0:
        prev_dev.value = -1
    if set_dev_fn is not None:
        set_dev_fn(int(device_id))
    try:
        unreg_fn(c_void_p(ptr))
        ret = int(reg_fn(c_void_p(ptr), c_uint64(nbytes), c_uint64(_ACL_HOST_REG_PINNED)))
        if ret != 0:
            raise RuntimeError(f"aclrtHostRegisterV2(PINNED) failed: {ret}")
    finally:
        if set_dev_fn is not None and prev_dev.value >= 0 and prev_dev.value != device_id:
            set_dev_fn(prev_dev.value)


def unregister_host_mmap(host_tensor: torch.Tensor | None = None, *, cpu_ptr: int = 0) -> int:
    """Undo HostRegister for ``host_tensor`` (or raw ``cpu_ptr``). Returns 0 on success."""
    native_op = _ascend_op("unregister_pinned_host_mmap")
    if native_op is not None and host_tensor is not None:
        native_op(host_tensor)
        return 0

    ptr = int(host_tensor.data_ptr()) if host_tensor is not None else int(cpu_ptr)
    if not ptr:
        return -1

    acl = _load_ascendcl()
    if acl is None:
        return -1
    _, unreg_fn, _, _ = acl
    return int(unreg_fn(c_void_p(ptr)))


class NPUHostRegistrar:
    """``SharedOffloadRegion``-compatible HostRegistrar backed by ACL HostRegisterV2."""

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = int(device_id)

    def register_host(self, ptr: int, num_bytes: int) -> bool:
        if ptr <= 0 or num_bytes <= 0:
            return False
        try:
            _ensure_npu_acl_context()
            acl = _load_ascendcl()
            if acl is None:
                return False
            reg_fn, unreg_fn, set_dev_fn, get_dev_fn = acl
            prev_dev = c_int(-1)
            if get_dev_fn is not None and get_dev_fn(ctypes.byref(prev_dev)) != 0:
                prev_dev.value = -1
            if set_dev_fn is not None:
                set_dev_fn(self.device_id)
            try:
                unreg_fn(c_void_p(int(ptr)))
                return (
                    int(reg_fn(c_void_p(int(ptr)), c_uint64(int(num_bytes)), c_uint64(_ACL_HOST_REG_PINNED)))
                    == 0
                )
            finally:
                if set_dev_fn is not None and prev_dev.value >= 0 and prev_dev.value != self.device_id:
                    set_dev_fn(prev_dev.value)
        except Exception as exc:
            logger.warning("NPUHostRegistrar.register_host failed: %s", exc)
            return False

    def unregister_host(self, ptr: int) -> None:
        if ptr <= 0:
            return
        try:
            ret = unregister_host_mmap(cpu_ptr=int(ptr))
            if ret != 0:
                logger.warning("NPUHostRegistrar.unregister_host(%#x) returned %d", ptr, ret)
        except Exception as exc:
            logger.warning("NPUHostRegistrar.unregister_host failed: %s", exc)
