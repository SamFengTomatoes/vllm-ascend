"""Compare 910B4 HcPost against the block expansion in graph mode."""

from functools import partial

import torch
from bench_ring import measure
from verify_devices import verified_devices
from vllm.model_executor.layers.openpangu_v2 import OpenPanguMHC

from vllm_ascend.utils import enable_custom_op


def hc(streams, output, post, mix):
    return torch.ops._C_ascend.npu_hc_post(
        output.unsqueeze(0), streams.unsqueeze(0), post.unsqueeze(0), mix.unsqueeze(0)
    ).squeeze(0)


@torch.inference_mode()
def main():
    torch.npu.set_device(verified_devices()[0])
    enable_custom_op()
    torch.manual_seed(777)
    for n in [4, 32, 512]:
        streams = torch.randn(n, 4, 2560, dtype=torch.bfloat16)
        y = torch.randn(n, 2560, dtype=torch.bfloat16)
        post = torch.rand(n, 4)
        mix = torch.randn(n, 4, 4).softmax(-1)
        args = [i.npu() for i in (streams, y, post, mix)]
        want = OpenPanguMHC.expand(streams, y, post, mix)
        got = hc(*args).cpu()
        assert got.shape == want.shape
        err = (got.float() - want.float()).norm() / want.float().norm()
        print("errors", n, err.item(), flush=True)
        assert err < 0.005
        for func in [OpenPanguMHC.expand, hc]:
            print("replay", n, func.__name__, measure(partial(func, *args)), flush=True)


if __name__ == "__main__":
    main()
