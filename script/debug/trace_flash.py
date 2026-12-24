"""Diagnostic vLLM worker extension for comparing identical short prefills."""

import os

import torch
from safetensors.torch import save_file


class Trace:
    pass


records = {}
step = 0


def trace(module, args, out):
    global step
    if step >= 6:
        return
    kind = type(module).__name__
    if kind not in {
        "OpenPanguV2ForCausalLM",
        "OpenPanguMHC",
        "FlashMLA",
        "FlashBlock",
        "OpenPanguMoE",
        "OpenPanguMLP",
        "AscendOpenPanguSlotConv",
        "OpenPanguSlotConv",
        "VocabParallelEmbedding",
        "AscendVocabParallelEmbedding",
    }:
        return
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
        return
    a = out[0] if isinstance(out, tuple) else out
    if not torch.is_tensor(a) or a.ndim < 2 or a.size(0) != 4:
        return
    records[f"{len(records):04}_{kind}"] = a.detach().clone()
    if kind == "OpenPanguV2ForCausalLM":
        save_file(
            {k: t.cpu().contiguous() for k, t in records.items()},
            f"/project/logs/trace-{os.getpid()}-{step}.safetensors",
        )
        print("Flash trace", os.getpid(), step, len(records), flush=True)
        records.clear()
        step += 1


hook = torch.nn.modules.module.register_module_forward_hook(trace)
