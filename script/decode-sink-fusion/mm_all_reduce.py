# -*- coding: utf-8 -*-
"""4-card TP check (cards 0-3): npu_mm_all_reduce_base vs matmul -> all_reduce at the decode o_proj shape.

Run with: torchrun --nproc_per_node 4 mm_all_reduce.py
"""
import os
import time

import torch
import torch_npu
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
dist.init_process_group(backend="hccl", world_size=4, rank=rank)
# Operator doc: the communicator handle comes from the HCCL backend.
hcom = dist.distributed_c10d._get_default_group()._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
M, K, N = 32, 1536, 2560  # one TP4 rank of the decode o_proj
torch.manual_seed(100 + rank)  # each rank holds a different partial product


def graph_time(fn, reps=50):
    s = torch.npu.Stream()
    with torch.npu.stream(s):
        for _ in range(3):
            fn()
    torch.npu.synchronize()
    dist.barrier()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(reps):
            fn()
    torch.npu.synchronize()
    g.replay()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    return (time.perf_counter() - start) * 1e6 / (5 * reps)


def report(name, ref, got, t_base, t_fused):
    ref, got = ref.float().cpu(), got.float().cpu()
    err = (got - ref).norm().item() / ref.norm().item()
    scale = ref.abs().max().item()
    absrel = (got - ref).abs().max().item() / scale
    if rank == 0:
        print(f"[{name}] error relative to result magnitude: overall {err:.2e}, worst element {absrel:.2e}")
        print(f"[{name}] device time per call (NPU graph, 4 cards): matmul + all_reduce {t_base:7.1f} us   fused {t_fused:7.1f} us")


try:
    # --- BF16 x BF16 ---
    x = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    w = torch.randn(K, N, dtype=torch.bfloat16, device="npu")

    def base_bf16():
        y = x @ w
        dist.all_reduce(y)
        return y

    def fused_bf16():
        return torch_npu.npu_mm_all_reduce_base(x, w, hcom)

    ref = base_bf16()
    dist.barrier()
    got = fused_bf16()
    torch.npu.synchronize()
    report("BF16 x BF16", ref, got, graph_time(base_bf16), graph_time(fused_bf16))

    # --- INT8 activation x INT8 weight (our weights are INT4 and fit losslessly) ---
    s_act = torch.rand(M, 1, device="npu") * 0.01 + 0.001
    s_w = torch.rand(1, N, device="npu") * 0.001 + 0.0001
    x_i = torch.randint(-127, 128, (M, K), dtype=torch.int8, device="npu")
    w_i = torch.randint(-127, 128, (N, K), dtype=torch.int8, device="npu")

    def base_int8():
        y = (x_i.float() * s_act) @ (w_i.float() * s_w.reshape(-1, 1)).T
        dist.all_reduce(y)
        return y.to(torch.bfloat16)

    attempts = {
        "pertoken_scale=act, dequant_scale=weight(fp32)": dict(
            pertoken_scale=s_act.reshape(-1).float().contiguous(), dequant_scale=s_w.reshape(-1).float().contiguous()
        ),
        "pertoken_scale=act, dequant_scale=weight(trans)": None,
    }
    ref = base_int8()
    for name, kw in attempts.items():
        try:
            dist.barrier()
            if kw is None:
                kw = dict(
                    pertoken_scale=s_act.reshape(-1).float().contiguous(),
                    dequant_scale=torch_npu.npu_trans_quant_param(s_w.reshape(1, -1).float().contiguous()),
                )
            y = torch_npu.npu_mm_all_reduce_base(x_i, w_i.t(), hcom, **kw)
            torch.npu.synchronize()
            report(f"INT8 x INT8, {name}", ref, y, graph_time(base_int8), graph_time(lambda: torch_npu.npu_mm_all_reduce_base(x_i, w_i.t(), hcom, **kw)))
            break
        except Exception as e:  # noqa: BLE001
            if rank == 0:
                print(f"[INT8 x INT8, {name}] FAILED {type(e).__name__}: {str(e)[:220]}")
except Exception as e:  # noqa: BLE001
    print(f"[rank {rank}] FAILED {type(e).__name__}: {str(e)[:400]}")
finally:
    dist.barrier()
    dist.destroy_process_group()
