# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline, data-free ModelSlim export for openPangu 2.0 Flash.

Use a dedicated output directory. Run one process per device with distinct
--rank and the same --world-size. After all workers exit, run --finalize.
The input snapshot must be immutable. MTP tensors are preserved unquantized.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
W4, W8 = "W4A8_DYNAMIC", "W8A8_DYNAMIC"


def scheme(key: str) -> str:
    parts = key.split(".")
    if parts[:2] != ["model", "layers"] or not key.endswith(".weight"):
        return "FLOAT"
    layer = int(parts[2])
    if layer >= 46:
        return "FLOAT"
    if parts[3:-1] in (["self_attn", "q_b_proj"], ["self_attn", "o_proj"]):
        return W8
    if parts[3] == "mlp" and parts[-2] in ("gate_proj", "up_proj", "down_proj"):
        if parts[4] == "experts":
            return W4
        if layer < 2 or parts[4] == "shared_experts":
            return W8
    return "FLOAT"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def convert(group, kind, device):
    from msmodelslim.core.quantization_format.common.pack import process_scale, w4a8_pack_int4
    from msmodelslim.core.quantization_schema.qal import QDType, QStorage
    from msmodelslim.core.quantizer.base import QConfig
    from msmodelslim.core.quantizer.impl.minmax import WeightPerChannelMinmax
    from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz

    cfg = QConfig(
        dtype="int4" if kind == W4 else "int8",
        scope="per_channel",
        method="ssz" if kind == W4 else "minmax",
        symmetric=True,
    )
    quant = (WeightPerChannelSsz if kind == W4 else WeightPerChannelMinmax)(cfg)
    # Stacking output rows preserves the per-channel reduction axis.
    x = torch.cat(list(group.values())).to(device).float()
    quant.init_weight(QStorage(QDType.FLOAT, x))
    restored = quant()
    scale = quant.get_q_param().ext["scale"].float().reshape(-1, 1)
    values = quant.get_q_storage().value.to(torch.int8)
    if not (scale.isfinite() & (scale > 0)).all():
        raise ValueError(f"Invalid scale in {next(iter(group))}")
    if kind == W4 and ((values < -8) | (values > 7)).any():
        raise ValueError("Invalid signed INT4 code")
    out = {}
    start = 0
    for key, original in group.items():
        end = start + len(original)
        prefix = key.removesuffix(".weight")
        q = values[start:end].cpu().contiguous()
        if kind == W4:
            q = w4a8_pack_int4(q)
            bias = process_scale(prefix, restored[start:end].float(), 16)
            out[prefix + ".scale_bias"] = bias.cpu().contiguous()
        out[key] = q
        out[prefix + ".weight_scale"] = scale[start:end].cpu().contiguous()
        out[prefix + ".weight_offset"] = torch.zeros_like(out[prefix + ".weight_scale"])
        start = end
    return out


def keys_for(key):
    yield key
    kind = scheme(key)
    if kind in (W4, W8):
        yield key + "_scale"
        yield key + "_offset"
    if kind == W4:
        yield key.removesuffix("weight") + "scale_bias"


@torch.no_grad()
def export_shard(src, dst, names, device):
    out = {}
    groups = defaultdict(list)
    with safe_open(src, framework="pt") as f:
        if set(f.keys()) != set(names):
            raise ValueError(f"Index mismatch in {src.name}")
        for key in names:
            kind = scheme(key)
            if kind == "FLOAT":
                out[key] = f.get_tensor(key)
            else:
                groups[kind, tuple(f.get_slice(key).get_shape())].append(key)
        for (kind, _), keys in groups.items():
            batch = 8 if kind == W4 else 1
            for i in range(0, len(keys), batch):
                group = {k: f.get_tensor(k) for k in keys[i : i + batch]}
                out.update(convert(group, kind, device))
        if set(out) != {k for name in names for k in keys_for(name)}:
            raise ValueError(f"Output mismatch for {src.name}")
        tmp = dst.with_suffix(".part")
        save_file(out, tmp, metadata={"format": "pt"})
        tmp.replace(dst)
    return digest(dst)


def finalize(src, dst, shards, fingerprint):
    desc, mapping = {}, {}
    size = 0
    for filename, names in shards.items():
        path = dst / filename
        stamp = json.loads((dst / ".progress" / (filename + ".json")).read_text())
        if stamp != {"source": fingerprint, "sha256": digest(path)}:
            raise ValueError(f"Checksum mismatch {filename}")
        with safe_open(path, framework="pt") as f, safe_open(src / filename, framework="pt") as orig:
            expected = {}
            for name in names:
                shape = orig.get_slice(name).get_shape()
                kind = scheme(name)
                for key in keys_for(name):
                    expected[key] = kind
                    tensor = f.get_slice(key)
                    target = shape
                    dtype = orig.get_slice(name).get_dtype()
                    if kind != "FLOAT":
                        if key == name:
                            target = [shape[0] // (2 if kind == W4 else 1), shape[1]]
                            dtype = "I8"
                        else:
                            target = [shape[0], 16 if key.endswith("down_proj.scale_bias") else 1]
                            dtype = "F32"
                    if tensor.get_shape() != target or tensor.get_dtype() != dtype:
                        raise ValueError(f"Invalid output layout for {key}")
                    mapping[key] = filename
                    size += f.get_tensor(key).nbytes
            if set(expected) != set(f.keys()):
                raise ValueError(f"Wrong tensor set {filename}")
            desc.update(expected)
        print("verified", filename, flush=True)
    for p in src.iterdir():
        if p.is_file() and p.name != INDEX and p.suffix in (".json", ".txt", ".jinja", ".model", ".py", ".md", ""):
            shutil.copyfile(p, dst / p.name)
    # ModelSlim reports the visible dynamic linear method as the model type.
    desc.update(group_size=0, model_quant_type=W8)
    write_json(dst / "quant_model_description.json", desc)
    write_json(dst / INDEX, {"metadata": {"total_size": size}, "weight_map": mapping})
    print("verified export", len(mapping), size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    src, dst = args.source.resolve(), args.output.resolve()
    if src == dst or not 0 <= args.rank < args.world_size:
        parser.error("Require separate output and valid rank")
    config = json.loads((src / "config.json").read_text())
    if config["model_type"] != "openpangu_v2" or config["num_hidden_layers"] != 46:
        parser.error("Expected openPangu 2.0 Flash")
    index = json.loads((src / INDEX).read_text())["weight_map"]
    counts = Counter(map(scheme, index))
    if counts[W4] != 33792 or counts[W8] != 230:
        raise ValueError(counts)
    shards = defaultdict(list)
    for key, name in index.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(name)
        shards[name].append(key)
    fingerprint = digest(src / INDEX) + ":" + digest(src / "config.json")
    if args.finalize:
        finalize(src, dst, shards, fingerprint)
        return
    if (dst / INDEX).exists():
        raise FileExistsError("Refusing to modify a finalized export")
    progress = dst / ".progress"
    progress.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    for name in sorted(shards)[args.rank :: args.world_size]:
        stamp = progress / (name + ".json")
        if stamp.exists():
            saved = json.loads(stamp.read_text())
            if saved != {"source": fingerprint, "sha256": digest(dst / name)}:
                raise ValueError(f"Refusing to resume mismatched {name}")
            continue
        print("start", args.rank, name, flush=True)
        sha = export_shard(src / name, dst / name, shards[name], args.device)
        write_json(stamp, {"source": fingerprint, "sha256": sha})
        print("done", args.rank, name, sha, flush=True)


if __name__ == "__main__":
    main()
