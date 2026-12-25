# SPDX-License-Identifier: Apache-2.0
"""Verify 32 intermediate snapshots, split prefill, forks, and speculative rollback on one idle NPU."""

import argparse

import torch
import torch_npu

from vllm_ascend.ops.triton.openpangu_mome import checkpoint_window


def check(dim):
    torch.manual_seed(20261225)
    w = (torch.randn(3, dim) * 0.1).bfloat16()
    weight = w.npu()
    data = torch.randn(4096, dim).bfloat16()
    backing = torch.full((40, 65536), -7, dtype=torch.bfloat16, device="npu")
    pages = backing[:, 512 : 512 + dim * 6].view(40, 6, dim)
    ids = torch.randperm(32, dtype=torch.int32) + 1
    table = ids[None].npu()

    def run(x, pos, offsets, tab):
        flags = (pos[offsets[:-1].long()] > 0).int() if offsets is not None else None
        return checkpoint_window(x, weight, pages, offsets, tab, pos, flags, 128)

    def prefill(lo, hi):
        return run(
            data[lo:hi].npu(), torch.arange(lo, hi).npu(), torch.tensor([0, hi - lo], dtype=torch.int32).npu(), table
        )

    def verify(ref, actual):
        err = (actual.float() - ref.float()).norm() / ref.float().norm()
        assert err < 0.001, (dim, float(err))

    def reference(seq):
        x = seq.float()
        return seq[2:] + (x[:-2] * w[0] + x[1:-1] * w[1] + x[2:] * w[2]).bfloat16()

    full = prefill(0, 4096).cpu()
    expected = reference(torch.cat([data.new_zeros(2, dim), data]))
    verify(expected, full)
    dense = pages.cpu()
    for k, slot in enumerate(ids.tolist(), 1):
        pp = torch.arange(k * 128 - 6, k * 128)
        assert torch.equal(dense[slot, pp % 6], data[pp]), (dim, k)
    backing.fill_(-7)
    edges = [0, 126, 129, 256, 257, 1025, 4096]
    for lo, hi in zip(edges, edges[1:]):
        verify(expected[lo:hi], prefill(lo, hi).cpu())
    shared = pages[ids[0].item()].cpu()
    inp = torch.zeros(12, dim, device="npu", dtype=torch.bfloat16)
    tab = torch.zeros(3, 2, device="npu", dtype=torch.int32)
    pos = torch.zeros(12, device="npu", dtype=torch.long)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        run(inp, pos, None, tab)
        g = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(g, stream=stream):
            out = run(inp, pos, None, tab)
    torch.npu.current_stream().wait_stream(stream)
    for start in (125, 126, 127, 128):
        for accepted in (1, 2, 3, 4):
            histories = [data[:start], data[:start]]
            for j in range(2):
                s = len(histories[0])
                inp_cpu = torch.randn(3, 4, dim).bfloat16()
                inp.copy_(inp_cpu.flatten(0, 1))
                pos.copy_((torch.tensor([s, s, 0])[:, None] + torch.arange(4)).flatten())
                for r in range(2):
                    parent = int(ids[0]) if start == 128 else 33 + r
                    if not j and start != 128:
                        for i in range(start - 2, start):
                            pages[parent, i % 6].copy_(data[i])
                    tab[r].copy_(torch.tensor([parent, 35 + r], dtype=torch.int32))
                g.replay()
                y = out.cpu().view(3, 4, dim)
                for r in range(2):
                    seq = torch.cat([histories[r][-2:], inp_cpu[r]])
                    verify(reference(seq), y[r])
                    histories[r] = torch.cat([histories[r], inp_cpu[r, :accepted]])
                assert torch.equal(shared, pages[int(ids[0])].cpu())
    assert (pages[0].cpu() == -7).all()
    print("PASS", dim, "32 pages, split prefill, 16 graph fork/rollback cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, required=True)
    torch.npu.set_device(parser.parse_args().device)
    for dim in (512, 1024, 1536, 3072):
        check(dim)
