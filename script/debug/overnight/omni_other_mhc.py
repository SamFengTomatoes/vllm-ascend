"""OpenPangu 32×4×2560 合成输入，完整 RMS→Post→[RMS]→Pre→RMS 对照。
CPU 默认。隔离 NPU 上用 --npu 0，要求当前 vllm_ascend 自定义算子、omni_custom_ops 和 Triton。
"""

import argparse
import json
import statistics
from pathlib import Path

import torch

EPS = 1e-6
M = 4
D = 2560
T = 32
BF = torch.bfloat16


def load_omni(library):
    import torch_npu  # noqa: F401

    if library is None:
        import omni_custom_ops  # noqa: F401
    else:
        torch.ops.load_library(str(library.resolve(strict=True)))


def sinkhorn(x):
    mix = x.softmax(-1) + EPS
    mix = mix / (mix.sum(-2, keepdim=True) + EPS)
    for _ in range(19):
        mix = mix / (mix.sum(-1, keepdim=True) + EPS)
        mix = mix / (mix.sum(-2, keepdim=True) + EPS)
    return mix


def rms(x, gamma):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()).to(BF)


def formula(y, x, p, m, phi, scale, bias, g1, g0, g2):
    streams = (m.transpose(-2, -1) @ x.float() + p.unsqueeze(-1) * rms(y, g0).float().unsqueeze(1)).to(BF)
    if g2 is not None:
        streams = rms(streams.flatten(1), g2).view_as(streams)
    flat = streams.flatten(1).float()
    logits = (flat @ phi.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    u, v, w = logits.split([4, 4, 16], -1)
    pre = (u * scale[0] + bias[:4]).sigmoid() + EPS
    new_post = 2 * (v * scale[1] + bias[4:8]).sigmoid()
    new_score = (w * scale[2] + bias[8:]).reshape(-1, 4, 4)
    h = (streams.float() * pre.unsqueeze(-1)).sum(1).to(BF)
    return rms(h, g1), new_post, new_score, streams


def inputs(seed, edge=False):
    rng = torch.Generator().manual_seed(seed)

    def rand(*size):
        return torch.randn(*size, generator=rng)

    y = rand(T, D).to(BF)
    if edge:
        y[0] = 0
        y[8] *= 1e-4
        y[24, 0] = 256
    x = rand(T, M, D).to(BF)
    post = 2 * rand(T, M).sigmoid()
    mix = sinkhorn(rand(T, M, M))
    return y, x, post, mix


def setup(block, device, sink):
    rng = torch.Generator().manual_seed(75)

    def rnd(*shape):
        return torch.randn(*shape, generator=rng)

    phi = (rnd(24, M * D) * 0.004).to(device)
    scale = torch.tensor([0.2, 0.3, 0.4], device=device)
    bias = (rnd(24) * 0.1).to(device)
    g0, g1, gm = [(1 + 0.2 * rnd(n)).to(BF).to(device) for n in (D, D, M * D)]
    weights = (phi, scale, bias, g1.float(), g0.float(), gm.float() if block else None)
    xs = [v.to(device, copy=True) for v in inputs(71)]
    if device == "cpu":
        from omni_reference import cpu_mixer

        mixer = cpu_mixer(20)
        mixer.norm_gamma.fill_(1)
        mixer.phi.weight.copy_(phi)
        mixer.branch_alpha.copy_(scale)
        mixer.branch_beta.copy_(bias)

        def base():
            y, x, p, m = xs
            s = mixer.expand(x, rms(y, g0), p, m)
            if block:
                s = rms(s.flatten(1), gm).view_as(s)
            h, gate, mix = mixer(s)
            return rms(h, g1), gate, mix, s

        def mega():
            return formula(*xs, *weights)
    else:
        import torch_npu

        def base():
            y, x, p, m = xs
            y = torch_npu.npu_rms_norm(y, g0, 1e-5)[0]
            s = torch.ops._C_ascend.npu_hc_post(y[None], x[None], p[None], m[None]).squeeze(0)
            if block:
                s = torch_npu.npu_rms_norm(s.flatten(1), gm, 1e-5)[0].view_as(s)
            h, gate, mix = torch.ops._C_ascend.npu_hc_pre_v2(s, phi, scale, bias, 4, 20, EPS, EPS)
            return torch_npu.npu_rms_norm(h, g1, 1e-5)[0], gate, mix, s

        def mega():
            return torch.ops.custom.npu_ai_infra_mega_mhc(
                *xs,
                *weights,
                norm_eps=1e-5,
                mhc_pre_norm_eps=EPS,
                hc_eps=EPS,
                compute_mode=0,
            )

    def complete():
        h, p, score, s = mega()
        return h, p, sink(score), s

    return xs, {"baseline": base, "raw_incomplete": mega, "with_sinkhorn": complete}


def diff(ref, got):
    result = {}
    for key, a, b in zip(("mlp_input", "post", "mix", "streams"), ref, got, strict=True):
        a, b = a.cpu(), b.cpu()
        if a.shape != b.shape or a.dtype != b.dtype or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(key)
        delta = a.float() - b.float()
        bits = torch.int16 if a.dtype == BF else torch.int32
        result[key] = {
            "changed": int((a.view(bits) != b.view(bits)).sum()),
            "size": a.numel(),
            "relative_l2": float(delta.norm() / a.float().norm().clamp_min(1e-12)),
            "max": float(delta.abs().max()),
        }
    return result


def graph(fn, stream):
    for _ in range(4):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g, stream=stream):
        out = fn()
    return g, out


def elapsed(g, n):
    a = torch.npu.Event(enable_timing=True)
    b = torch.npu.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    torch.npu.synchronize()
    return 1000 * a.elapsed_time(b) / n


def run(block, stream=None, engine="torch"):
    sink = sinkhorn
    if engine == "triton":
        from omni_other_sink import sinkhorn4

        sink = sinkhorn4
    xs, ops = setup(block, "npu:0" if stream else "cpu", sink)
    report = {"middle_rms": block, "sinkhorn": engine, "controls": []}
    graphs = {k: graph(f, stream) for k, f in ops.items()} if stream else {}
    fixed = [x.data_ptr() for x in xs]
    for seed in (71, 72, 71):
        for dst, src in zip(xs, inputs(seed, seed == 72), strict=True):
            dst.copy_(src)
        out = {}
        for name, fn in ops.items():
            if stream:
                g, v = graphs[name]
                g.replay()
            else:
                v = fn()
            out[name] = tuple(x.to("cpu", copy=True) for x in v)
        if fixed != [x.data_ptr() for x in xs]:
            raise ValueError("input pointer")
        h, p, scores, s = out["raw_incomplete"]
        report["controls"].append(
            {
                "seed": seed,
                "complete": diff(out["baseline"], out["with_sinkhorn"]),
                "normalized_on_cpu": diff(out["baseline"], (h, p, sinkhorn(scores), s)),
                "raw_score_row_error": float((scores.sum(-1) - 1).abs().max()),
            }
        )
    report["bitwise"] = not any(v["changed"] for row in report["controls"] for v in row["complete"].values())
    if graphs:
        for g, _ in graphs.values():
            for _ in range(5):
                g.replay()
        from omni_sweep import sweep

        report["sweep"] = sweep({k: lambda i, fn=fn: fn() for k, fn in ops.items()}, stream)
        times = []
        for i in range(12):
            order = list(graphs)
            if i % 2:
                order.reverse()
            times.append({k: elapsed(graphs[k][0], 48) for k in order})
        report["timings_us"] = times
        report["median_us"] = {k: statistics.median(t[k] for t in times) for k in graphs}
        report["paired_saving_us"] = statistics.median(t["baseline"] - t["with_sinkhorn"] for t in times)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npu", type=int, choices=[0])
    p.add_argument("--sinkhorn", choices=["torch", "triton"], default="triton")
    p.add_argument("--library", type=Path, help="仅限已核验的本地 custom_ops_lib.so")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        if args.npu is None:
            reports = [run(b) for b in (False, True)]
        else:
            from vllm_ascend.utils import bootstrap_custom_op_env

            bootstrap_custom_op_env(include_vendor_lib=True)
            load_omni(args.library)
            import vllm_ascend.vllm_ascend_C  # noqa: F401

            torch.npu.set_device(0)
            stream = torch.npu.Stream()
            with torch.npu.stream(stream):
                reports = [run(b, stream, args.sinkhorn) for b in (False, True)]
    result = json.dumps(
        {
            "device": "cpu_simulation" if args.npu is None else "npu:0",
            "steps": 20,
            "eps": 1e-5,
            "reports": reports,
        },
        allow_nan=False,
    )
    if args.o:
        with args.o.open("x") as f:
            print(result, file=f)
    print(result)
