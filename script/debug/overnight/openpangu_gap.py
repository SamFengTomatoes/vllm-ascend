# SPDX-License-Identifier: Apache-2.0
"""Bounded host-only recorder for isolated OpenPangu sync runs.

Pre-create OPENPANGU_GAP_DIR. One engine or runner thread per process.
Records contain wall time, monotonic time, scalar metadata and a label.
"""

import mmap
import os
import struct
import time

_directory = os.getenv("OPENPANGU_GAP_DIR")
_record = struct.Struct("<QQq40s")
_capacity = 1048576
_pid = -1
_offset = 0
_buffer = None


def _open(pid):
    global _buffer, _pid, _offset
    path = os.path.join(_directory, f"gap-{pid}-{time.time_ns()}.bin")
    size = _capacity * _record.size
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        if hasattr(os, "posix_fallocate"):
            os.posix_fallocate(fd, 0, size)
        else:
            os.ftruncate(fd, size)
        _buffer = mmap.mmap(fd, size)
    finally:
        os.close(fd)
    _pid, _offset = pid, 0


def mark(name: str, value: int = -1) -> None:
    global _directory, _offset
    if not _directory:
        return
    pid = os.getpid()
    if pid != _pid:
        try:
            _open(pid)
        except OSError as exc:
            _directory = None
            print(f"OpenPangu gap recording disabled: {exc}", flush=True)
            return
    if _offset < _capacity * _record.size:
        _record.pack_into(
            _buffer,
            _offset,
            time.time_ns(),
            time.monotonic_ns(),
            value,
            name.encode("ascii"),
        )
        _offset += _record.size
