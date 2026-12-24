"""Validate physical card ownership before testing a tiny BF16 matrix product."""

import ctypes
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

PHYSICAL = (4, 5, 6, 7)


def verified_devices():
    nodes = {p.name for p in Path("/dev").glob("davinci[0-9]*")}
    if nodes != {f"davinci{i}" for i in PHYSICAL}:
        raise RuntimeError(f"Unexpected device nodes: {nodes}")
    if os.environ.get("ASCEND_VISIBLE_DEVICES") != "4,5,6,7":
        raise RuntimeError("Require physical cards 4,5,6,7 only")
    if torch.npu.device_count() != len(PHYSICAL):
        raise RuntimeError("Expected four NPUs")
    acl = ctypes.CDLL("libascendcl.so")
    selected = []
    for dev in PHYSICAL:
        logical = ctypes.c_int32(-1)
        physical = ctypes.c_int32(-1)
        if acl.aclrtGetLogicDevIdByPhyDevId(dev, ctypes.byref(logical)):
            raise RuntimeError(f"Cannot map physical card {dev}")
        if acl.aclrtGetPhyDevIdByLogicDevId(logical, ctypes.byref(physical)) or physical.value != dev:
            raise RuntimeError(f"Mismatch on {dev}")
        print(f"physical={dev} logical={logical.value}", flush=True)
        selected.append(logical.value)
    if len(set(selected)) != 4:
        raise RuntimeError("Duplicate mapping")
    return selected


if __name__ == "__main__":
    for logical in verified_devices():
        with torch.npu.device(logical):
            name = torch.npu.get_device_name(logical)
            x = torch.ones(16, 16, device=f"npu:{logical}", dtype=torch.bfloat16)
            torch.testing.assert_close((x @ x).cpu().float(), torch.full((16, 16), 16.0))
            print(name, "BF16 matmul OK", flush=True)
