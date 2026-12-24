"""Compare the proposed ModelSlim selectors with the independent tensor layout."""

import json
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path

import yaml
from offline_snapshot import ROOT


def test_recipe():
    spec = yaml.safe_load(Path(__file__).with_name("openpangu_w4a8.yaml").read_text())["spec"]
    weights = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    groups = spec["process"][0]["configs"]
    selected = {}
    for group in groups:
        q = group["qconfig"]
        assert q["act"]["scope"] == "per_token" and q["act"]["dtype"] == "int8"
        assert q["weight"]["scope"] == "per_channel"
        for key in weights:
            name = key.removesuffix(".weight")
            if any(fnmatchcase(name, p) for p in group["exclude"]):
                continue
            if any(fnmatchcase(name, p) for p in group["include"]):
                assert key.endswith(".weight") and name not in selected
                selected[name] = q["weight"]["dtype"]
    expected = {}
    for i in range(46):
        base = f"model.layers.{i}"
        for proj in ("q_b_proj", "o_proj"):
            expected[f"{base}.self_attn.{proj}"] = "int8"
        for proj in ("gate_proj", "up_proj", "down_proj"):
            shared = "" if i < 2 else "shared_experts."
            expected[f"{base}.mlp.{shared}{proj}"] = "int8"
            if i >= 2:
                for j in range(256):
                    expected[f"{base}.mlp.experts.{j}.{proj}"] = "int4"
    assert selected == expected
    print(Counter(selected.values()))
