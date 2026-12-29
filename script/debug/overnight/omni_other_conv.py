"""固定 BS8、每请求 4 行、页内稳态的独立布局对照，不接入服务。
五行候选需要独立初始化。按接受长度 1–4 滚动，逐步检查历史、输入和输出。
"""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from omni_other_mhc import elapsed, graph, load_omni

BF = torch.bfloat16
B = 8
SLOTS = torch.tensor([5, 7, 3, 6, 1, 4, 8, 2], dtype=torch.int32)
START = torch.arange(B, dtype=torch.int32) + 8200


def counterexample():
    # K=3，首行仅 w2 非零。环形实现卷积+残差，conv_mode=1 将滤波值清零。
    original = 2 + 2 * 3
    reset = 2
    ring = [96, 97, 98, 99, 100, 101]
    # 前一步从位置 98 开始验证 4 枚，提交一枚后需要 97 和 98。
    due = [ring[(99 - 2) % 6], ring[(99 - 1) % 6]]
    return {
        "first_filter": [original, reset],
        "ring_required": due,
        "first_five_aliased": ring[:2],
        "linear5": ring[1:3],
        "boundary_new_and_old_pages": 2,
    }


def prepare(c, device):
    rng = torch.Generator().manual_seed(500 + c)

    def sample(*shape):
        return torch.randn(*shape, generator=rng).to(BF)

    hist = sample(B, 2, c)
    pages = torch.zeros(B + 1, 6, c, dtype=BF)
    states = torch.zeros(B + 1, 5, c, dtype=BF)
    for i, s in enumerate(SLOTS.tolist()):
        pages[s, (int(START[i]) - 2) % 6] = hist[i, 0]
        pages[s, (int(START[i]) - 1) % 6] = hist[i, 1]
        states[s, -2:] = hist[i]
    table = torch.zeros(B, 1024, dtype=torch.int32)
    table[:, 64] = SLOTS
    data = NS(
        weight=(sample(3, c) * 0.05).to(device),
        pages=pages.to(device),
        states=states.to(device),
        slots=SLOTS.to(device),
        table=table.to(device),
        pos=torch.empty(32, device=device, dtype=torch.int64),
        start=torch.empty(B, device=device, dtype=torch.int32),
        valid=torch.full((B,), 4, device=device, dtype=torch.int32),
        x=torch.empty(B, 4, c, device=device, dtype=BF),
    )
    steps = []
    first = START.clone()
    valid = torch.full((B,), 4, dtype=torch.int32)
    for j in range(6):
        x = sample(B, 4, c)
        a = torch.cat((hist, x), dim=1)
        after = torch.arange(B, dtype=torch.int32).add(j).remainder(4).add(1)
        steps.append((first, valid, x, a))
        hist = torch.stack([a[i, v : v + 2] for i, v in enumerate(after.tolist())])
        first = first + after
        valid = after
    return data, steps


def load(data, step):
    first, valid, x, _ = step
    data.pos.copy_((first[:, None] + torch.arange(4)).flatten())
    data.start.copy_(first)
    data.valid.copy_(valid)
    data.x.copy_(x)


def oracle(a, w, fused):
    t = a.float()
    p = t[:, :4] * w[0].float() + t[:, 1:5] * w[1].float()
    if fused:
        return (p + t[:, 2:] * (w[2].float() + 1)).to(BF)
    return (p + t[:, 2:] * w[2].float()).to(BF) + a[:, 2:]


def simulation(data, mode):
    seq = []
    for i, s in enumerate(data.slots.tolist()):
        start = int(data.start[i])
        if mode == "ring":
            h = data.pages[s, [(start - 2) % 6, (start - 1) % 6]]
            data.pages[s, [(start + j) % 6 for j in range(4)]] = data.x[i]
        else:
            pos = int(data.valid[i]) - 1
            h = data.states[s, pos : pos + 2].clone()
            data.states[s] = torch.cat([h[1:], data.x[i]])
        seq.append(torch.cat([h, data.x[i]]))
    return oracle(torch.stack(seq), data.weight, mode == "fused")


def make(data, mode, npu):
    if not npu:
        return lambda: simulation(data, mode)
    if mode == "ring":
        from vllm_ascend.ops.triton.openpangu_mome import checkpoint_window

        def baseline():
            return checkpoint_window(
                data.x.flatten(0, 1),
                data.weight,
                data.pages,
                None,
                data.table,
                data.pos,
                None,
                128,
            ).view_as(data.x)

        return baseline

    def candidate():
        result = torch.ops.custom.npu_ai_infra_fused_causal_conv1d(
            data.x,
            data.weight,
            data.states,
            cache_indices=data.slots,
            num_accepted_tokens=data.valid,
            num_computed_tokens=data.start,
            max_query_len=4,
            residual_connection=int(mode == "fused"),
            conv_mode=1,
            inplace=False,
            activation=None,
            max_draft_tokens=7,
        )
        return result if mode == "fused" else result + data.x

    return candidate


def changes(a, b):
    if a.dtype != b.dtype or a.shape != b.shape or not torch.isfinite(b).all():
        raise ValueError("output dtype/shape/nonfinite")
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def trial(c, stream=None):
    npu = stream is not None
    device = "npu:0" if npu else "cpu"
    plans = {}
    results = {}
    ref = []
    for mode in ("ring", "fused", "separate"):
        data, steps = prepare(c, device)
        load(data, steps[0])
        op = make(data, mode, npu)
        if npu:
            pages = data.pages.clone()
            state = data.states.clone()
            g, out = graph(op, stream)
            plans[mode] = (g, out, data)
            data.pages.copy_(pages)
            data.states.copy_(state)
        stats = []
        for j, step in enumerate(steps):
            load(data, step)
            if npu:
                g.replay()
            else:
                out = op()
            got = out.to("cpu", copy=True)
            first, _, x, a = step
            if not torch.equal(data.x.cpu(), x):
                raise ValueError("mutated input")
            if mode == "ring":
                ref.append(got)
                pages = data.pages.cpu()
                observed = torch.stack(
                    [pages[s, [(int(first[i]) + k - 2) % 6 for k in range(6)]] for i, s in enumerate(SLOTS.tolist())]
                )
                want = a
                reserved = pages[0]
            else:
                state = data.states.cpu()
                observed = state[SLOTS.long()]
                reserved = state[0]
                want = a[:, 1:]
            delta = got.float() - ref[j].float()
            stats.append(
                {
                    "output_changed": changes(ref[j], got),
                    "max_abs": float(delta.abs().max()),
                    "relative_l2": float(delta.norm() / ref[j].float().norm().clamp_min(1e-12)),
                    "state_changed": changes(want, observed),
                    "reserved_nonzero": int(reserved.count_nonzero()),
                    "vs_cpu_oracle": changes(oracle(a, data.weight.cpu(), False), got),
                }
            )
        results[mode] = stats
    report = {"channels": c, "rows": B * 4, "steps": results}
    if npu:
        from omni_sweep import sweep

        # Same synthetic position sequence, separate layer storage per invocation.
        layers = {}
        for mode in plans:
            calls = []
            for _ in range(40):
                data, steps = prepare(c, device)
                load(data, steps[0])
                calls.append(make(data, mode, True))
            layers[mode] = calls
        report["sweep"] = sweep({k: lambda i, a=v: a[i]() for k, v in layers.items()}, stream)
        times = []
        for i in range(12):
            order = list(plans)
            if i % 2:
                order.reverse()
            times.append({k: elapsed(plans[k][0], 48) for k in order})
        report["median_us"] = {k: statistics.median(t[k] for t in times) for k in plans}
        report["paired_saving_us"] = {
            k: statistics.median(t["ring"] - t[k] for t in times) for k in ("fused", "separate")
        }
        report["timings_us"] = times
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npu", type=int, choices=[0])
    p.add_argument("--library", type=Path, help="仅限已核验的本地 custom_ops_lib.so")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        sizes = (1024, 512, 1536)
        if args.npu is None:
            reports = [trial(c) for c in sizes]
        else:
            load_omni(args.library)

            torch.npu.set_device(0)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                reports = [trial(c, stream) for c in sizes]
    out = json.dumps(
        {
            "device": "cpu_simulation" if args.npu is None else "npu:0",
            "standalone_only": True,
            "counterexample": counterexample(),
            "reports": reports,
        },
        allow_nan=False,
    )
    if args.o:
        with args.o.open("x") as f:
            print(out, file=f)
    print(out)
