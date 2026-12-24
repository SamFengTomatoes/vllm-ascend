"""Compare the optimized prefill path with the original eager reference on NPU."""

import torch
from verify_devices import verified_devices

from vllm_ascend.ops.openpangu_paged import verify_conv
from vllm_ascend.ops.triton.openpangu_mome import prefill_window


def run(c):
    torch.manual_seed(44)
    original = torch.randn(9, 65536, dtype=torch.bfloat16, device="npu")
    copy = original.clone()
    a, b = [v[:, 2048 : 2048 + 6 * c].view(-1, 6, c) for v in (original, copy)]
    w = torch.randn(3, c, device="npu", dtype=torch.bfloat16)
    for lengths, first in [
        ([1, 4, 509], [0, 0, 0]),
        ([4, 3, 1], [1, 4, 509]),
        ([4, 8, 2048], [2, 6, 510]),
        ([7, 2, 5], [0, 0, 1]),
        ([1, 1, 1], [7, 2, 5]),
    ]:
        loc = torch.tensor([0] + lengths, dtype=torch.int32).cumsum(0, dtype=torch.int32).npu()
        slots = torch.tensor([3, 8, 2], dtype=torch.int32).npu()
        pos = torch.cat([torch.arange(f, f + n) for f, n in zip(first, lengths)]).npu()
        flags = (torch.tensor(first) > 0).int().npu()
        x = torch.randn(sum(lengths), c, dtype=torch.bfloat16, device="npu")
        y = verify_conv(x, w, a, loc, slots, pos)
        z = prefill_window(x, w, b, loc, slots, pos, flags)
        assert torch.equal(y.cpu(), z.cpu()), (c, first, "output")
        assert torch.equal(original.cpu(), copy.cpu()), (c, first, "state")
    print(c, "exact", flush=True)


torch.npu.set_device(verified_devices()[0])
for dim in (512, 1024, 1536, 3072):
    run(dim)
