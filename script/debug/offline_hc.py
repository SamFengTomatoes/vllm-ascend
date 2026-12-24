"""Compare the 0.30 Ascend pre-mix with real OpenPangu mixer weights."""

import torch
from offline_real import weights
from offline_snapshot import ROOT
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import OpenPanguMHC
from vllm.transformers_utils.config import get_config

from vllm_ascend.utils import enable_custom_op


@torch.inference_mode()
def test_hc():
    torch.npu.set_device(verified_devices()[0])
    enable_custom_op()
    cfg = get_config(str(ROOT), trust_remote_code=False)
    torch.manual_seed(112)
    for layer in (0, 15, 45):
        for component in ("attn", "mlp"):
            mod = OpenPanguMHC(cfg)
            mod.load_state_dict(weights(f"model.layers.{layer}.{component}_mhc_module."))
            phi = (mod.phi.weight * mod.norm_gamma).npu()
            for n in [1, 8, 256]:
                x = torch.randn(n, 4, cfg.hidden_size, dtype=torch.bfloat16)
                ref = mod(x)
                got = torch.ops._C_ascend.npu_hc_pre_v2(
                    x.npu(),
                    phi,
                    mod.branch_alpha.npu(),
                    mod.branch_beta.npu(),
                    mod.streams,
                    mod.steps,
                    mod.norm_eps,
                    mod.eps,
                )
                errors = []
                for a, b in zip(got, ref, strict=True):
                    assert a.shape == b.shape
                    error = (a.cpu().float() - b.float()).norm() / b.float().norm()
                    errors.append(error.item())
                print(layer, component, n, errors, flush=True)
                assert max(errors) < 0.01
