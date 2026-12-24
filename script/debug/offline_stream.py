"""Run all main BF16 layers with strict loading, one at a time, for next-token checks."""

import torch
import torch.nn.functional as F
from offline_real import ROOT, weights
from tokenizers import Tokenizer
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguMHC,
    OpenPanguReferenceDecoderLayer,
)
from vllm.transformers_utils.config import get_config


@torch.inference_mode()
def test_stream():
    device = f"npu:{verified_devices()[0]}"
    cfg = get_config(ROOT, trust_remote_code=False)
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    prompts = ["中国的首都是", "1+1=", "The capital of France is"]
    ids = [[cfg.bos_token_id] + tokenizer.encode(s, add_special_tokens=False).ids for s in prompts]
    embedding = weights("model.embed_tokens.")["weight"]
    streams = [embedding[s].unsqueeze(1).expand(-1, cfg.mhc_num_stream, -1).contiguous().to(device) for s in ids]
    del embedding
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = OpenPanguReferenceDecoderLayer(cfg, i)
        layer.load_state_dict(weights(f"model.layers.{i}."), strict=True, assign=True)
        layer.to(device)
        streams = [layer(x)[0] for x in streams]
        assert all(torch.isfinite(x).all() for x in streams)
        print("BF16 layer", i, "tensors", len(layer.state_dict()), flush=True)
        del layer
    merge = OpenPanguMHC(cfg, merge=True)
    merge.load_state_dict(weights("model.merge_mhc_module."), strict=True)
    merge.to(device)
    last = merge(torch.stack([x[-1] for x in streams]))
    norm = weights("model.norm.")["weight"].to(device)
    hidden = F.rms_norm(last, (cfg.hidden_size,), norm, cfg.rms_norm_eps)
    logits = F.linear(hidden, weights("lm_head.")["weight"].to(device)).float().cpu()
    assert logits.shape == (len(ids), cfg.vocab_size) and torch.isfinite(logits).all()
    from safetensors.torch import save_file

    save_file({"logits": logits}, "/project/artifacts/reference-last.safetensors")
    for prompt, row in zip(prompts, logits):
        top = row.topk(5)
        print(
            prompt,
            [(tokenizer.decode([j]), j, round(z, 2)) for j, z in zip(top.indices.tolist(), top.values.tolist())],
            flush=True,
        )
