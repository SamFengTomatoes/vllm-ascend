"""Run on an idle project device. Check data-dependent rollback on real NPU."""

import torch
import torch_npu
from verify_devices import verified_devices

from vllm_ascend.ops.openpangu_paged import verify_conv


def check(channels, decode=verify_conv):
    torch.manual_seed(20261224)
    x = torch.randn(21, channels).bfloat16()
    w = (torch.randn(3, channels) * 0.1).bfloat16()
    page = torch.randn(7, 65536).bfloat16().npu()
    history = page[:, 2048 : 2048 + channels * 6].view(7, 6, channels)
    wt = w.npu()
    offsets = torch.tensor([0, 4, 5, 21], dtype=torch.int32)
    slot = torch.tensor([5, 1, 4], dtype=torch.int32)
    p = torch.cat([torch.arange(n) for n in offsets.diff().tolist()])
    y = verify_conv(x.npu(), wt, history, offsets.npu(), slot.npu(), p.npu())
    assert y.isfinite().all()
    committed = {5: list(x[:4]), 1: list(x[4:5]), 4: list(x[5:])}
    for s, rows in committed.items():
        for i in range(max(0, len(rows) - 6), len(rows)):
            assert torch.equal(history[s, i % 6].cpu(), rows[i])
    print("prefill", channels, "ok", flush=True)

    inputs = torch.zeros(16, channels, dtype=x.dtype, device="npu")
    slots = torch.zeros(4, dtype=torch.int32, device="npu")
    positions = torch.zeros(16, dtype=torch.long, device="npu")
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(2):
            decode(inputs, wt, history, None, slots, positions)
        graph = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(graph, stream=stream):
            out = decode(inputs, wt, history, None, slots, positions)
    torch.npu.current_stream().wait_stream(stream)
    errors = []
    for step in range(8):
        order = [5, 1, 4, 0] if step % 2 else [4, 5, 1, 0]
        if step == 4:
            committed[4] = []
        cur = torch.randn(4, 4, channels).bfloat16()
        pos = torch.tensor([len(committed.get(s, [])) for s in order])[:, None] + torch.arange(4)
        slots.copy_(torch.tensor(order, dtype=torch.int32))
        positions.copy_(pos.flatten())
        inputs.copy_(cur.flatten(0, 1))
        graph.replay()
        actual = out.cpu().reshape_as(cur)
        for b, s in enumerate(order[:-1]):
            prev = ([torch.zeros(channels), torch.zeros(channels)] + committed[s])[-2:]
            seq = torch.stack(prev + list(cur[b])).float()
            ref = cur[b] + (seq[:4] * w[0] + seq[1:5] * w[1] + seq[2:] * w[2]).bfloat16()
            errors.append((ref.float() - actual[b].float()).norm() / ref.float().norm())
            for k in range(4):
                assert torch.equal(history[s, int(pos[b, k]) % 6].cpu(), cur[b, k])
            committed[s].extend(cur[b, : 1 + (step + b) % 4])
    print("replay", channels, max(errors).item(), flush=True)
    assert max(errors) < 0.001


if __name__ == "__main__":
    torch.npu.set_device(verified_devices()[0])
    for dim in (512, 1024, 1536, 3072):
        check(dim)
