"""Paired CPU teacher-forcing regression, using uncalibrated local examples."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from offline_export_logits import DESC, ROOT, SimulatedLinear, read
from offline_snapshot import ROOT as SOURCE
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from vllm.model_executor.layers.openpangu_v2 import (
    OpenPanguMHC,
    OpenPanguReferenceDecoderLayer,
)
from vllm.transformers_utils.config import get_config

TEXTS = [
    "长江发源于青藏高原，自西向东流经多个省份，最终注入东海。",
    "图书馆每周一闭馆。小林想借两本历史书，决定星期二上午再去。",
    "一辆汽车每小时行驶六十公里，连续行驶三小时，全程共一百八十公里。",
    "深度学习模型的训练通常需要大量数据。推理时，模型使用已经学到的参数生成结果。",
    "At sea level, pure water freezes at zero degrees Celsius and boils at one hundred degrees Celsius.",
    "A small bird landed on a branch outside the window, then flew away when the door opened.",
    "def square(x):\n    return x * x\n\nassert square(5) == 25\n",
    "SELECT city, COUNT(*) FROM customers GROUP BY city ORDER BY city;\n",
]


@torch.inference_mode()
def main():
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    cfg = get_config(ROOT, trust_remote_code=False)
    seqs = [[cfg.bos_token_id] + tok.encode(s, add_special_tokens=False).ids for s in TEXTS]
    targets = torch.tensor([v for s in seqs for v in s[1:]])
    print(
        "samples",
        len(TEXTS),
        "tokens",
        len(targets),
        "sha",
        hashlib.sha256(json.dumps(seqs).encode()).hexdigest(),
    )
    index = json.loads((SOURCE / "model.safetensors.index.json").read_text())["weight_map"]
    embedding = read("model.embed_tokens.weight")
    initial = [embedding[s[:-1]].unsqueeze(1).expand(-1, cfg.mhc_num_stream, -1).contiguous() for s in seqs]
    del embedding
    values = {}
    for option in ("bf16", "sim"):
        streams = initial
        for i in range(cfg.num_hidden_layers):
            with torch.device("meta"):
                layer = OpenPanguReferenceDecoderLayer(cfg, i)
            params = {}
            prefix = f"model.layers.{i}."
            for name in layer.state_dict():
                key = prefix + name
                if option == "bf16":
                    with safe_open(SOURCE / index[key], framework="pt") as reader:
                        params[name] = reader.get_tensor(key)
                elif DESC[key] == "FLOAT":
                    params[name] = read(key)
                else:
                    layer.set_submodule(name.removesuffix(".weight"), SimulatedLinear(key))
            layer.load_state_dict(params, strict=True, assign=True)
            streams = [layer(x)[0] for x in streams]
            assert all(torch.isfinite(x).all() for x in streams)
            print(option, i, flush=True)
            del layer, params
        merge = OpenPanguMHC(cfg, merge=True)
        merge.load_state_dict({k: read("model.merge_mhc_module." + k) for k in merge.state_dict()})
        h = F.rms_norm(
            merge(torch.cat(streams)),
            (cfg.hidden_size,),
            read("model.norm.weight"),
            cfg.rms_norm_eps,
        )
        logits = F.linear(h, read("lm_head.weight")).float()
        assert torch.isfinite(logits).all()
        print(
            option,
            "nll",
            F.cross_entropy(logits, targets).item(),
            "ppl",
            math.exp(F.cross_entropy(logits, targets).item()),
        )
        values[option] = logits
    a, b = values.values()
    print("top1 matches", (a.argmax(1) == b.argmax(1)).sum().item(), len(targets))
    print(
        "top5 contains BF16 top1",
        (a.argmax(1, keepdim=True) == b.topk(5).indices).any(1).sum().item(),
    )
    print("mean cos", F.cosine_similarity(a, b).mean().item())
    print(
        "mean KL",
        F.kl_div(b.log_softmax(1), a.log_softmax(1), log_target=True, reduction="batchmean").item(),
    )
    save_file(
        {"targets": targets, **values},
        str(Path("/project/artifacts/quality-regression.safetensors")),
    )


if __name__ == "__main__":
    main()
