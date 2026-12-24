"""CPU reference over all exported layers, including per-token A8 simulation."""

import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguMHC,
    OpenPanguReferenceDecoderLayer,
)
from vllm.transformers_utils.config import get_config

ROOT = Path("/project/weights/openPangu-2.0-Flash-W4A8-ssz")
INDEX = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
DESC = json.loads((ROOT / "quant_model_description.json").read_text())


def read(key):
    with safe_open(ROOT / INDEX[key], framework="pt") as f:
        return f.get_tensor(key)


class SimulatedLinear(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.w = None

    def forward(self, x):
        if self.w is None:
            q = read(self.name)
            if DESC[self.name] == "W4A8_DYNAMIC":
                q = torch.stack(((q << 4) >> 4, q >> 4), 1).flatten(0, 1)
            self.w = (q.float() * read(self.name + "_scale")).bfloat16()
        scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
        quantized = (x.float() / scale).round().clamp(-127, 127) * scale
        return F.linear(quantized.bfloat16(), self.w)


@torch.inference_mode()
def test_reference():
    cfg = get_config(ROOT, trust_remote_code=False)
    counts = Counter(v for k, v in DESC.items() if k.endswith(".weight"))
    assert counts["W4A8_DYNAMIC"] == 33792 and counts["W8A8_DYNAMIC"] == 230
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompts = ["中国的首都是", "1+1=", "The capital of France is"]
    ids = [[cfg.bos_token_id] + tok.encode(s, add_special_tokens=False).ids for s in prompts]
    embed = read("model.embed_tokens.weight")
    streams = [embed[s].unsqueeze(1).expand(-1, cfg.mhc_num_stream, -1).contiguous() for s in ids]
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = OpenPanguReferenceDecoderLayer(cfg, i)
        prefix = f"model.layers.{i}."
        params = {}
        for name in layer.state_dict():
            key = prefix + name
            if DESC[key] == "FLOAT":
                params[name] = read(key)
            else:
                layer.set_submodule(name.removesuffix(".weight"), SimulatedLinear(key))
        layer.load_state_dict(params, strict=True, assign=True)
        streams = [layer(x)[0] for x in streams]
        assert all(torch.isfinite(x).all() for x in streams)
        print("quant layer", i, flush=True)
        del layer
    merge = OpenPanguMHC(cfg, merge=True)
    merge.load_state_dict({k: read("model.merge_mhc_module." + k) for k in merge.state_dict()})
    last = merge(torch.stack([x[-1] for x in streams]))
    hidden = F.rms_norm(last, (cfg.hidden_size,), read("model.norm.weight"), cfg.rms_norm_eps)
    logits = F.linear(hidden, read("lm_head.weight")).float()
    assert torch.isfinite(logits).all()
    save_file({"logits": logits}, "/project/artifacts/quantized-last.safetensors")
    ref = load_file("/project/artifacts/reference-last.safetensors")["logits"]
    for prompt, idx, original, cos in zip(prompts, logits.argmax(1), ref.argmax(1), F.cosine_similarity(logits, ref)):
        print(
            prompt,
            "top1",
            int(idx),
            tok.decode([int(idx)]),
            "reference",
            int(original),
            "cos",
            float(cos),
            flush=True,
        )
