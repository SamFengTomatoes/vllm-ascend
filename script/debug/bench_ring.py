"""NPU microbench only. Compare MoME state access with and without page gaps."""

import statistics
from functools import partial

import torch
import torch_npu
from verify_devices import verified_devices

from vllm_ascend.ops.openpangu_paged import verify_conv


def measure(fn):
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(5):
            fn()
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph, stream=stream):
            for _ in range(5):
                out = fn()
        times = []
        for _ in range(9):
            begin = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(20):
                graph.replay()
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end) * 10)
    del out
    return round(statistics.median(times), 3)


def run(fn=verify_conv):
    torch.npu.set_device(verified_devices()[0])
    torch.manual_seed(7)
    raw = torch.zeros(2048, 65536, dtype=torch.bfloat16, device="npu")
    for batch in [1, 8]:
        slots = torch.arange(batch, device="npu", dtype=torch.int32) * 41 + 1
        pos = torch.arange(batch * 4, device="npu") + 8192
        for c in [512, 1024, 1536, 3072]:
            w = torch.randn(3, c, dtype=raw.dtype, device="npu")
            x = torch.randn(4 * batch, c, dtype=raw.dtype, device="npu")
            for pages in (
                raw[:, 2048 : 2048 + 6 * c].view(2048, 6, c),
                raw[:, : 6 * c].contiguous().view(2048, 6, c),
            ):
                elapsed = measure(partial(fn, x, w, pages, None, slots, pos))
                print(
                    "replay us",
                    fn.__name__,
                    batch,
                    c,
                    pages.stride(0),
                    elapsed,
                    flush=True,
                )


if __name__ == "__main__":
    run()
