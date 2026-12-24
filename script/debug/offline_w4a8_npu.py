"""Check ModelSlim packed weights against the 910B4 A8W4 grouped matmul kernel."""

import torch
import torch.nn.functional as F
import torch_npu
from safetensors.torch import load_file
from verify_devices import verified_devices


@torch.inference_mode()
def test_w4a8_npu():
    logical = verified_devices()[0]
    device = f"npu:{logical}"
    torch.npu.set_device(logical)
    from vllm_ascend.quantization.methods.w4a8.w4a8 import (
        AscendW4A8DynamicFusedMoEMethod,
    )
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    method = object.__new__(AscendW4A8DynamicFusedMoEMethod)
    data = load_file("/project/artifacts/smoke-expert-2-0.safetensors")
    torch.manual_seed(42)
    inputs = torch.randn(16, 2560, dtype=torch.bfloat16)

    def run(proj, x):
        prefix = "model.layers.2.mlp.experts.0." + proj + "."
        raw = data[prefix + "weight"]
        scales = data[prefix + "weight_scale"]
        signed = torch.stack(((raw << 4) >> 4, raw >> 4), dim=1).flatten(0, 1)
        xq, xs = torch_npu.npu_dynamic_quant(x.to(device))
        ref = F.linear(xq.cpu().float() * xs.cpu().float().view(-1, 1), signed.float() * scales)
        w = torch_npu.npu_format_cast(raw.T.contiguous()[None].to(device), ACL_FORMAT_FRACTAL_NZ)
        w = method._pack_to_int32(w)
        scale = method._process_scale(scales[None])
        bias = data[prefix + "scale_bias"].sum(1).unsqueeze(0).to(device)
        groups = torch.tensor([len(x)], dtype=torch.int64, device=device)
        result = torch_npu.npu_grouped_matmul(
            x=[xq],
            weight=[w],
            scale=[scale],
            bias=[bias],
            per_token_scale=[xs],
            split_item=2,
            group_type=0,
            group_list=groups,
            group_list_type=1,
            output_dtype=torch.bfloat16,
        )[0].cpu()
        error = (result.float() - ref).norm() / ref.norm()
        print(proj, "NPU vs unpacked", float(error), flush=True)
        assert error < 0.01
        return result

    h = F.silu(run("gate_proj", inputs)) * run("up_proj", inputs)
    run("down_proj", h)
