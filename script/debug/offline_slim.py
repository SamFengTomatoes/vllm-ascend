"""Run real ModelSlim per-channel SSZ and per-token A8 on a single routed expert."""

from pathlib import Path

import torch
import torch.nn.functional as F
from msmodelslim.core.quantization_format.common.pack import (
    process_scale,
    w4a8_pack_int4,
)
from msmodelslim.core.quantization_schema.qal import QDType, QStorage
from msmodelslim.core.quantizer.base import QConfig
from msmodelslim.core.quantizer.impl.minmax import ActPerTokenMinmax
from msmodelslim.core.quantizer.impl.ssz import WeightPerChannelSsz
from offline_real import weights
from safetensors.torch import load_file, save_file


@torch.no_grad()
def test_quantize_expert():
    prefix = "model.layers.2.mlp.experts.0."
    original = weights(prefix)
    packed = {}
    wcfg = QConfig(dtype="int4", scope="per_channel", method="ssz", symmetric=True)
    acfg = QConfig(dtype="int8", scope="per_token", method="minmax", symmetric=True)
    for key, tensor in original.items():
        assert key in {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
        name = prefix + key.removesuffix(".weight")
        quantizer = WeightPerChannelSsz(wcfg)
        quantizer.init_weight(QStorage(QDType.FLOAT, tensor.float()))
        restored = quantizer()
        q = quantizer.get_q_storage().value.to(torch.int8)
        assert q.min() >= -8 and q.max() <= 7
        scale = quantizer.get_q_param().ext["scale"].float().reshape(-1, 1)
        torch.testing.assert_close(q.float() * scale, restored.float())
        data = w4a8_pack_int4(q)
        assert data.shape == (tensor.shape[0] // 2, tensor.shape[1])
        packed[name + ".weight"] = data
        packed[name + ".weight_scale"] = scale
        packed[name + ".weight_offset"] = torch.zeros_like(scale)
        packed[name + ".scale_bias"] = process_scale(name, restored.float(), 16)
        assert packed[name + ".scale_bias"].shape == (
            len(tensor),
            16 if "down_proj" in key else 1,
        )
    assert len(packed) == 12
    path = Path("/project/artifacts/smoke-expert-2-0.safetensors")
    save_file(packed, path)
    reread = load_file(path)
    torch.manual_seed(42)
    x = torch.randn(16, 2560)

    def linear(proj, x, quant):
        if not quant:
            return F.linear(x, original[proj + ".weight"].float())
        name = prefix + proj
        data = reread[name + ".weight"]
        q = torch.stack(((data << 4) >> 4, data >> 4), dim=1).flatten(0, 1)
        w = q.float() * reread[name + ".weight_scale"]
        torch.testing.assert_close(process_scale(name, w, 16), reread[name + ".scale_bias"])
        a = ActPerTokenMinmax(acfg)(x)
        return F.linear(a.float(), w)

    def run(quant):
        h = F.silu(linear("gate_proj", x, quant)) * linear("up_proj", x, quant)
        return linear("down_proj", h, quant)

    base = run(False)
    approx = run(True)
    assert torch.isfinite(approx).all() and approx.norm() > 0
    print(
        "artifact bytes",
        path.stat().st_size,
        "expert mean cosine",
        float(F.cosine_similarity(base, approx).mean()),
        "relative_l2",
        float((base - approx).norm() / base.norm()),
    )
