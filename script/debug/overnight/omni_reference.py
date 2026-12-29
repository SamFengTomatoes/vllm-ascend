"""Load just the CPU reference class from a trusted, pinned vLLM checkout."""

import ast
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS

import torch


def cpu_mixer(steps):
    root = os.environ.get("VLLM_SRC")
    if not root:
        raise RuntimeError("Set VLLM_SRC to the pinned vLLM checkout for the CPU mHC reference")
    path = Path(root) / "vllm/model_executor/layers/openpangu_v2.py"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != "07634f74c5cf7dc91a51a01e42edf948fff99256d8b370bc3a3905d2f2f54cff":
        raise ValueError("vLLM OpenPanguMHC source mismatch")
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "OpenPanguMHC")
    scope = {
        "F": torch.nn.functional,
        "torch": torch,
        "nn": torch.nn,
        "OpenPanguV2Config": object,
    }
    exec(compile(ast.Module([cls], type_ignores=[]), str(path), "exec"), scope)  # noqa: S102 - project worktree class
    return scope["OpenPanguMHC"](NS(mhc_num_stream=4, mhc_recur_norm=steps, hidden_size=2560, rms_norm_eps=1e-6))
