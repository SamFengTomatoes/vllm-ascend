"""Standalone DSA Pioneer graph comparison. Synthetic BF16 learned KV sink.

Original: split PA planes, SFA + fused sink/V. Pioneer: prepacked K576,
joint 128 sinks, then V. Includes Q concat except in the 'ready' lower bound.
No KV writes, cache conversion, Q projection, index selection or service.
"""

import argparse
import hashlib
import itertools
import json
import os
import statistics
from pathlib import Path

import ops_swa_sink as base
import torch

check = base.check
BF = base.BF
SCALE = base.SCALE
N, H, D, R, V, P, W = 32, 12, 512, 64, 128, 128, 2048
OP = "npu_ai_infra_sparse_flash_attention_pioneer"
MODES = ("base", "pioneer", "ready")


def pack(q, qr, heads):
    check(heads in (12, 16), "query heads")
    y = torch.cat((q, qr), -1)
    if heads == 16:
        y = torch.nn.functional.pad(y, (0, 0, 0, 4))
    return y


def generate(heads):
    s, cases = base.generate()
    s["packed"] = torch.cat((s["kv"], s["rope"]), -1)
    s["ks"] = torch.cat((s["sink"], s["pe"]), -1).to(BF).unsqueeze(1)
    s["vs"] = s["sink"].to(BF).unsqueeze(1)
    gen = torch.Generator().manual_seed(20261230)
    for j, c in enumerate(cases):
        del c["shadow"], c["joint"]
        if j:
            c["lens"] = torch.tensor([8196, 8195, 8194, 8193, 8192, 8191, 8190, 8189], dtype=torch.int32)
        end = (c["lens"][:, None] - 4 + torch.arange(4, dtype=torch.int32)).flatten()
        ids = [
            torch.cat(
                (
                    torch.randperm(e, generator=gen, dtype=torch.int32)[: W - 1],
                    torch.tensor([e], dtype=torch.int32),
                )
            )
            for e in end.tolist()
        ]
        c["idx"] = torch.stack(ids).unsqueeze(1)
        c["packed_q"] = pack(c["q"], c["qr"], heads)
        validate(s, c, heads)
    return s, cases


def validate(s, c, heads):
    for name, shape in {
        "q": (N, H, D),
        "qr": (N, H, R),
        "packed_q": (N, heads, D + R),
        "table": (8, 1024),
        "lens": (8,),
        "idx": (N, 1, W),
    }.items():
        typ = torch.int32 if name in ("table", "lens", "idx") else BF
        t = c[name]
        check(t.shape == shape and t.dtype == typ and t.is_contiguous(), "input " + name)
    table = c["table"]
    check(
        table[:, :66].unique().numel() == 528
        and table[:, :66].min() >= 2
        and table[:, :66].max() < base.PAGE_COUNT
        and not table[:, 66:].any(),
        "page IDs",
    )
    check(
        s["ends"].equal(torch.arange(4, N + 1, 4, dtype=torch.int32))
        and (c["lens"] >= W + 3).all()
        and (c["lens"] <= 66 * P).all(),
        "lengths",
    )
    last = (c["lens"][:, None] - 4 + torch.arange(4)).flatten()
    idx = c["idx"][:, 0]
    check(
        (idx >= 0).all()
        and (idx <= last[:, None]).all()
        and idx[:, -1].equal(last)
        and (idx.sort(-1).values.diff() > 0).all(),
        "causal top-k",
    )
    check(c["packed_q"].equal(pack(c["q"], c["qr"], heads)), "Q packing")
    check(
        s["packed"][..., :D].equal(s["kv"]) and s["packed"][..., D:].equal(s["rope"]),
        "KV packing",
    )
    check(
        s["ks"].shape == (P, 1, D + R)
        and s["vs"].shape == (P, 1, D)
        and s["ks"][:, :, :D].equal(s["vs"])
        and s["vs"][:, 0].float().equal(s["sink"])
        and s["ks"][:, 0, D:].float().equal(s["pe"]),
        "sink representation",
    )


def oracle(s, c):
    # Evaluate each row separately to bound memory. Compare joint softmax
    # with the original split/no-sink stats formula before BF16 rounding.
    out = []
    rounded = []
    context = []
    maximum = 0.0
    sink = s["sink"].double()
    pe = s["pe"].double()
    w = s["wv"].double().transpose(1, 2)
    for i in range(N):
        ids = c["idx"][i, 0].long()
        pages = c["table"][i // 4, ids // P].long()
        k = s["kv"][pages, ids % P, 0].double()
        rope = s["rope"][pages, ids % P, 0].double()
        q, qr = c["q"][i].double(), c["qr"][i].double()
        logits = (q @ k.T + qr @ rope.T) * SCALE
        learn = (q @ sink.T + qr @ pe.T) * SCALE
        shift = torch.maximum(logits.amax(1, keepdim=True), learn.amax(1, keepdim=True))
        m = (logits - shift).exp().sum(1, keepdim=True)
        scores = (learn - shift).exp()
        regular = logits.softmax(1) @ k

        def merge(x, m=m, scores=scores):
            return (m * x + scores @ sink) / (m + scores.sum(1, keepdim=True))

        packed = s["packed"][pages, ids % P, 0]
        all_k = torch.cat((s["ks"][:, 0], packed), 0).double()
        all_v = torch.cat((s["vs"][:, 0].double(), k), 0)
        all_q = c["packed_q"][i, :H].double()
        joint = ((all_q @ all_k.T) * SCALE).softmax(1) @ all_v
        maximum = max(maximum, float((joint - merge(regular)).abs().max()))
        out.append(torch.bmm(joint[:, None, :], w).flatten())
        rounded.append(torch.bmm(merge(regular.to(BF).double())[:, None, :], w).flatten())
        context.append(joint)
    check(maximum < 1e-10, "joint softmax")
    ref = torch.stack(out).to(BF)
    packed_round = base.project(torch.stack(context).to(BF).double(), s).to(BF)
    return {
        "fp64_max_abs": maximum,
        "rounding_only": base.delta(torch.stack(rounded).to(BF), packed_round),
    }, ref


def call(mode, s, x, fused, op, project, heads):
    kw = {
        "block_table": x["table"],
        "actual_seq_lengths_query": s["ends"],
        "actual_seq_lengths_kv": x["lens"],
        "sparse_block_size": 1,
        "layout_query": "TND",
        "layout_kv": "PA_BSND",
        "sparse_mode": 3,
        "attention_mode": 2,
    }
    if mode == "base":
        out, m, z = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=x["q"],
            key=s["kv"],
            value=s["kv"],
            query_rope=x["qr"],
            key_rope=s["rope"],
            sparse_indices=x["idx"],
            scale_value=SCALE,
            return_softmax_lse=True,
            **kw,
        )
        return fused(x["q"], x["qr"], s["sink"], s["pe"], SCALE, out, m, z, s["wv"], BF)
    q = x["packed_q"] if mode == "ready" else pack(x["q"], x["qr"], heads)
    out, _, _ = op(
        q,
        s["packed"],
        s["kv"],
        x["idx"],
        SCALE,
        key_sink=s["ks"],
        value_sink=s["vs"],
        return_softmax_lse=False,
        batch_invariant=False,
        **kw,
    )
    check(out.shape == (N, heads, D) and out.dtype == BF, "Pioneer context")
    return (
        project(
            out[:, :H].contiguous(),
            s["vt"],
            perm_x1=(1, 0, 2),
            perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2),
        )
        .reshape(N, H * V)
        .contiguous()
    )


def device(args, s, cases, refs):
    import torch_npu

    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env(include_vendor_lib=True)
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    if args.library:
        torch.ops.load_library(str(args.library.resolve(strict=True)))
    else:
        import omni_custom_ops  # noqa: F401

    op = getattr(torch.ops.custom, OP)
    sink = base.source_fn(args.sink_source)
    print("registered", op.default._schema, "heads", args.heads, flush=True)
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    result = {
        "card": os.environ.get("ASCEND_VISIBLE_DEVICES"),
        "torch_npu": str(torch_npu.__version__),
        "schema": str(op.default._schema),
        "baseline_sink_sha": base.SINK_HASH,
        "checks": [],
    }
    with torch.npu.stream(stream):
        s = {k: v.npu() for k, v in s.items()}
        x = {k: v.npu() for k, v in cases[0].items()}

        def invoke(m):
            return call(m, s, x, sink, op, torch_npu.npu_transpose_batchmatmul, args.heads)

        graphs = {}
        for mode in MODES:
            print("warmup", mode, flush=True)
            for _ in range(4):
                invoke(mode)
            torch.npu.synchronize()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, stream=stream):
                y = invoke(mode)
            graphs[mode] = g, y

        def ptrs():
            return [v.data_ptr() for v in (*s.values(), *x.values(), *(y for _, y in graphs.values()))]

        before = ptrs()
        seen = {}
        for i in (0, 0, 1, 0):
            for k, v in x.items():
                v.copy_(cases[i][k])
            snapshots = {}
            for m, (g, y) in graphs.items():
                eager = invoke(m).cpu()
                g.replay()
                z = y.cpu()
                check(
                    z.shape == (N, H * V) and z.dtype == BF and not base.delta(eager, z)["changed"],
                    "graph drift " + m,
                )
                check(
                    not base.delta(seen.setdefault((m, i), z), z)["changed"],
                    "repeat drift " + m,
                )
                snapshots[m] = z
            check(
                before == ptrs() and all(t.cpu().equal(cases[i][k]) for k, t in x.items()),
                "input drift",
            )
            check(
                not base.delta(snapshots["ready"], snapshots["pioneer"])["changed"],
                "packing drift",
            )
            record = {
                "case": i,
                "base_vs_pioneer": base.delta(snapshots["base"], snapshots["pioneer"]),
                "base_vs_oracle": base.delta(refs[i], snapshots["base"]),
                "pioneer_vs_oracle": base.delta(refs[i], snapshots["pioneer"]),
            }
            print(record, flush=True)
            result["checks"].append(record)
        result["exact"] = not any(c["base_vs_pioneer"]["changed"] for c in result["checks"])
        from omni_sweep import sweep

        result["sweep"] = sweep({k: lambda i, k=k: invoke(k) for k in MODES}, stream, 4, 20)
        for _ in range(8):
            for g, _out in graphs.values():
                g.replay()
        torch.npu.synchronize()
        rows = [{m: base.timed(graphs[m][0], 32) for m in order} for order in list(itertools.permutations(MODES)) * 3]
        check(all(v > 0 for r in rows for v in r.values()), "nonpositive duration")
        result.update(
            us=rows,
            median_us={m: statistics.median(r[m] for r in rows) for m in MODES},
            paired_saved_us={m: statistics.median(r["base"] - r[m] for r in rows) for m in MODES[1:]},
        )
    result["libraries"] = sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "libcust_opapi.so" in line or "custom_ops_lib" in line
        }
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npu", type=int, choices=(0,))
    p.add_argument("--heads", type=int, choices=(12, 16), default=12)
    p.add_argument("--library", type=Path)
    p.add_argument("--sink-source", type=Path)
    p.add_argument("-o", type=Path)
    a = p.parse_args()
    if a.o and a.o.exists():
        p.error("output exists")
    torch.set_num_threads(1)
    with torch.inference_mode():
        static, cases = generate(a.heads)
        checks, refs = zip(*(oracle(static, c) for c in cases), strict=True)
        report = {
            "synthetic": True,
            "heads": a.heads,
            "torch": str(torch.__version__),
            "cpu": checks,
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "prepacked_k576": True,
            "includes_v": True,
            "includes_cache_conversion": False,
        }
        if a.npu is not None:
            report["device"] = device(a, static, cases, refs)
    data = json.dumps(report, allow_nan=False, indent=2)
    if a.o:
        with a.o.open("x") as f:
            f.write(data + "\n")
    print(data)
