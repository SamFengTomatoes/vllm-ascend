# SPDX-License-Identifier: Apache-2.0
"""Check real Ascend postprocess copies and live table replay on an idle device."""

import torch
import torch_npu
from verify_devices import verified_devices
from vllm.model_executor.models.openpangu_v2 import _mome_slots

from vllm_ascend.ops.triton.mamba.postprocess import postprocess_mamba_fused_kernel


def check_postprocess(dim):
    def tensor(data, dtype=torch.int32):
        return torch.tensor(data, dtype=dtype, device="npu")

    # Four verification windows starting at 126. Only rows 1..3 reach 128.
    # Row 4 ends exactly on 128 and exercises a same-page copy with bias 3.
    # A decoy column detects accidental temporal indexing by accepted count.
    table = tensor([[1, 2, 11], [3, 4, 11], [5, 6, 11], [7, 8, 11], [9, 10, 11]])
    storage = torch.randn(12, 65536, dtype=torch.bfloat16)
    expected = storage.clone()
    for dst in (3, 5, 7):
        expected[dst, 1024 : 1024 + 6 * dim] = storage[dst + 1, 1024 : 1024 + 6 * dim]
    raw = storage.npu()
    state = raw[:, 1024 : 1024 + 6 * dim].view(12, 6, dim)
    accepted = tensor([1, 2, 3, 4, 4])
    out = accepted.clone()
    postprocess_mamba_fused_kernel[(5, 1, 1)](
        accepted,
        tensor([1, 1, 1, 1, 0]),
        tensor([4] * 5),
        tensor([126] * 4 + [124]),
        tensor([3] * 5),
        tensor([table.data_ptr()], torch.int64),
        table.stride(0),
        tensor([state.data_ptr()], torch.int64),
        tensor([state.stride(0) * 2], torch.int64),
        tensor([2]),
        tensor([6 * dim], torch.int64),
        tensor([-1]),
        tensor([0]),
        tensor([0]),
        tensor([0], torch.int64),
        out,
        None,
        5,
        block_size=128,
        COPY_BLOCK_SIZE=1024,
        CONV_STATE_DIM_FIRST=False,
    )
    assert torch.equal(raw.cpu(), expected), dim
    assert out.cpu().tolist() == [1, 2, 3, 4, 1]
    print("postprocess OK", dim, flush=True)


def check_replay():
    table = torch.tensor([[3, 5], [7, 8], [0, 0]], dtype=torch.int32, device="npu")
    pos = (torch.tensor([124, 126, 0])[:, None] + torch.arange(4)).flatten().npu()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(2):
            _mome_slots(table, pos, None, 128, 4)
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph, stream=stream):
            slots = _mome_slots(table, pos, None, 128, 4)
    torch.npu.current_stream().wait_stream(stream)
    graph.replay()
    assert slots.cpu().tolist() == [3, 8, 0]
    table.copy_(torch.tensor([[7, 8], [3, 5], [0, 0]], dtype=torch.int32))
    pos.copy_((torch.tensor([126, 124, 0])[:, None] + torch.arange(4)).flatten())
    graph.replay()
    assert slots.cpu().tolist() == [8, 3, 0]
    print("live table replay OK", flush=True)


if __name__ == "__main__":
    torch.npu.set_device(verified_devices()[0])
    torch.manual_seed(20261224)
    for width in (512, 1024, 1536, 3072):
        check_postprocess(width)
    check_replay()
