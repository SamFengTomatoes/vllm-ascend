"""Short BF16 checks on local, verified safetensors. Run inside the project container."""

import json

import pytest
import torch
import torch.nn.functional as F
from offline_snapshot import ROOT
from safetensors import safe_open
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import OpenPanguMHC, OpenPanguReferenceMLA
from vllm.transformers_utils.config import get_config


def weights(prefix):
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    names = [k for k in index if k.startswith(prefix)]
    assert names
    out = {}
    for shard in {index[k] for k in names}:
        with safe_open(ROOT / shard, framework="pt", device="cpu") as reader:
            for k in names:
                if index[k] == shard:
                    out[k[len(prefix) :]] = reader.get_tensor(k)
    return out


def compare(label, expected, actual, threshold=0.999):
    a, b = expected.cpu().float().flatten(1), actual.cpu().float().flatten(1)
    assert torch.isfinite(b).all() and torch.isfinite(a).all()
    cosine = F.cosine_similarity(a, b).min().item()
    error = (a - b).abs().max().item()
    relative = ((a - b).norm() / a.norm()).item()
    print(
        label,
        "min_token_cos",
        cosine,
        "max_abs",
        error,
        "relative_l2",
        relative,
        flush=True,
    )
    assert cosine >= threshold and relative < 0.05


@pytest.mark.parametrize("layer", [0, 1])
@torch.inference_mode()
def test_real(layer):
    device = f"npu:{verified_devices()[0]}"
    cfg = get_config(ROOT, trust_remote_code=False)
    prefix = f"model.layers.{layer}."
    mhc = OpenPanguMHC(cfg)
    attn = OpenPanguReferenceMLA(cfg, layer).bfloat16()
    mhc.load_state_dict(weights(prefix + "attn_mhc_module."), strict=True)
    attn.load_state_dict(weights(prefix + "self_attn."), strict=True)
    norm = weights(prefix + "input_layernorm.")["weight"]
    torch.manual_seed(1)
    x = torch.randn(17, cfg.mhc_num_stream, cfg.hidden_size, dtype=torch.bfloat16)

    def run(x, norm, sizes):
        parts = []
        state = None
        for chunk in x.split(sizes):
            y, _, _ = mhc(chunk)
            y = F.rms_norm(y, (cfg.hidden_size,), norm, cfg.rms_norm_eps)
            out, state = attn(y, state)
            parts.append(out.cpu())
        assert state.length == len(x)
        return torch.cat(parts)

    cpu = run(x, norm, [17])
    mhc.to(device)
    attn.to(device)
    x, norm = x.to(device), norm.to(device)
    full = run(x, norm, [17])
    compare(f"layer {layer} cpu/npu", cpu, full)
    compare(f"layer {layer} npu split", full, run(x, norm, [5, 11, 1]))
