"""Compare the fused verify path with real page prefill and NPU graph replay."""

from bench_ring import run
from probe_ring import check

from vllm_ascend.ops.triton.openpangu_mome import verify_window


def fused(x, weight, pages, offsets, slots, positions):
    assert offsets is None
    return verify_window(x, weight, pages, slots, positions)


if __name__ == "__main__":
    import torch
    from verify_devices import verified_devices

    torch.npu.set_device(verified_devices()[0])
    for dim in (512, 1024, 1536, 3072):
        check(dim, fused)
    run(fused)
