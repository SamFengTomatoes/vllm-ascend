"""Check the real checkpoint index and config without loading remote Python or tensors."""

import json
from collections import Counter
from pathlib import Path

from vllm.config.model_arch import ModelArchitectureConfig
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.model_arch_config_convertor import (
    ModelArchConfigConvertorBase,
)

ROOT = Path("/project/weights/openPangu-2.0-Flash/9ab8f4632b4abe7036ae91eb5bfb6d711dbdfdee")


def test_checkpoint_layout():
    cfg = get_config(ROOT, trust_remote_code=False)
    arch = ModelArchConfigConvertorBase(cfg, cfg).convert()
    assert isinstance(arch, ModelArchitectureConfig)
    assert arch.is_deepseek_mla and arch.head_size == 576
    assert arch.total_num_hidden_layers == 46 and arch.num_experts == 256
    assert cfg.num_nextn_predict_layers == 3
    assert cfg.max_position_embeddings >= 131072
    assert cfg.mhc_num_stream == 4 and cfg.use_mome
    weights = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    assert len(set(weights.values())) == 50
    kinds = {}
    for i in range(49):
        layer = f"model.layers.{i}."
        attn = layer + "self_attn."
        assert (layer + "eh_proj.weight" in weights) == (i >= 46)
        assert (attn + "indexer.wq_b.weight" in weights) == (i in cfg.dsa_layers)
        assert cfg.window_for_layer(i) == (2048 if i >= 46 else (512 if i % 3 else None))
        for name in (
            "qa_conv.weight",
            "compresskv_conv.weight",
            "o_conv.weight",
            "param_sink_compressed_kv",
            "param_sink_k_pe",
        ):
            assert attn + name in weights
        if i >= 46:
            continue
        for name in ("q_b_proj", "o_proj"):
            kinds[attn + name + ".weight"] = "W8A8_DYNAMIC"
        mlp = layer + "mlp."
        for proj in ("gate_proj", "up_proj", "down_proj"):
            if i < cfg.first_k_dense_replace:
                kinds[mlp + proj + ".weight"] = "W8A8_DYNAMIC"
                continue
            kinds[mlp + "shared_experts." + proj + ".weight"] = "W8A8_DYNAMIC"
            for expert in range(cfg.n_routed_experts):
                kinds[f"{mlp}experts.{expert}.{proj}.weight"] = "W4A8_DYNAMIC"
    missing = set(kinds).difference(weights)
    assert not missing, sorted(missing)[:5]
    assert Counter(kinds.values()) == {"W4A8_DYNAMIC": 33792, "W8A8_DYNAMIC": 230}
    print("Matched planned projections", Counter(kinds.values()))
    print("MLA width", arch.head_size, "indexed tensors", len(weights))
