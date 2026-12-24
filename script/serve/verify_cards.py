"""Verify exclusive device mapping before starting a four-card service."""

import ctypes
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    ids = [int(i) for i in os.environ["ASCEND_VISIBLE_DEVICES"].split(",")]
    nodes = {p.name for p in Path("/dev").glob("davinci[0-9]*")}
    if len(set(ids)) != 4 or nodes != {f"davinci{i}" for i in ids}:
        raise RuntimeError("Unexpected device nodes")
    if torch.npu.device_count() != 4:
        raise RuntimeError("Expected four visible NPUs")
    acl = ctypes.CDLL("libascendcl.so")
    logical = set()
    for card in ids:
        index = ctypes.c_int32(-1)
        actual = ctypes.c_int32(-1)
        if acl.aclrtGetLogicDevIdByPhyDevId(card, ctypes.byref(index)):
            raise RuntimeError(f"Cannot find logical device for card {card}")
        if acl.aclrtGetPhyDevIdByLogicDevId(index, ctypes.byref(actual)) or actual.value != card:
            raise RuntimeError(f"Mapping mismatch for physical card {card}")
        logical.add(index.value)
        print(f"physical={card} logical={index.value}")
    if logical != set(range(4)):
        raise RuntimeError(f"Unexpected logical devices {logical}")


if __name__ == "__main__":
    main()
