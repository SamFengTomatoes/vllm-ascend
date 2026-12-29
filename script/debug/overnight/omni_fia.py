"""离线 SWA512 对照。默认仅 CPU，--npu 0 使用隔离容器内的逻辑卡 0。

与 ops_swa_sink.py 放在同一目录。进程启动前用 PYTHONPATH 和
ASCEND_CUSTOM_OPP_PATH 配好 omni_custom_ops 及对应 OPP。仅测单层
SWA 选窗到 V 投影，输入 Q/KV 已就绪，不计公共 KV 写入和 Q 投影。
"""

import argparse
import json
import statistics
from pathlib import Path

import ops_swa_sink as sw
import torch
from ops_swa_sink import BF, SCALE, WIDTH, B, D, H, P, R, T, V, W, check, delta


def prepare():
    s, cases = sw.generate()
    s["ks"] = s["sink"].to(BF).view(P, 1, D)
    s["rs"] = s["pe"].to(BF).view(P, 1, R)
    s["mask"] = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
    for c in cases:
        c["positions"] = c["idx"][:, 0, -1].long().contiguous()
    return s, cases


def selected(pos):
    pos = pos.int().view(-1, 1)
    start = (pos + 1 - W).clamp_min(0)
    idx = start + torch.arange(W, device=pos.device, dtype=torch.int32)
    return torch.where(idx <= pos, idx, -1).unsqueeze(1)


def cpu(s, c):
    # 按 PA 每请求长度右对齐，独立重建 band 与物理页地址。
    right = c["lens"][:, None] - WIDTH + torch.arange(WIDTH)
    col = torch.arange(int(c["lens"].max()))
    diff = right.reshape(T, 1) - col
    ids = ((diff >= 0) & (diff < W)).nonzero()[:, 1].view(T, W)
    check(torch.equal(ids, selected(c["positions"])[:, 0]), "band")
    check(torch.equal(ids, c["idx"][:, 0]), "positions")
    rows = torch.arange(T)[:, None] // WIDTH
    page = c["table"][rows, ids // P]
    for name in ("kv", "rope"):
        cache = s[name].squeeze(2)
        check(cache.is_contiguous() and cache.data_ptr() == s[name].data_ptr(), "PA view")
        check(
            torch.equal(cache[page, ids % P], sw.gather(s[name], c["table"], c["idx"])),
            "PA address",
        )
    for name, ref in (("ks", "sink"), ("rs", "pe")):
        check(torch.equal(s[name][:, 0].float(), s[ref]), "sink cast")
    return sw.oracle(s, c)


def fia(ops, s, x, ends, lens, cores):
    kv = s["kv"].squeeze(2)
    shared = {
        "input_layout": "TND",
        "sparse_mode": 4,
        "pre_tokens": W - 1,
        "next_tokens": 0,
        "block_size": P,
    }
    # 每次回放使用新的长度，计入 metadata 成本，禁止跨批复用。
    meta = ops._npu_fused_infer_attention_sink_metadata(
        H,
        1,
        D,
        D,
        actual_seq_lengths=ends,
        actual_seq_lengths_kv=lens,
        batch_size=B,
        input_layout_kv="BnBsH",
        k_sink_num=P,
        rope_head_dim=R,
        aic_core_num=cores[0],
        aiv_core_num=cores[1],
        **shared,
    )
    return ops.npu_fused_infer_attention_sink(
        x["q"],
        kv,
        kv,
        query_rope=x["qr"],
        key_rope=s["rope"].squeeze(2),
        atten_mask=s["mask"],
        actual_seq_qlen=ends,
        actual_seq_kvlen=lens,
        block_table=x["table"],
        key_sink=s["ks"],
        key_rope_sink=s["rs"],
        value_sink=s["ks"],
        meta_data=meta,
        num_query_heads=H,
        num_key_value_heads=1,
        softmax_scale=SCALE,
        inner_precise=0,
        return_softmax_lse=False,
        **shared,
    )[0]


def device(args, static, cases, refs):
    import torch_npu

    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env(include_vendor_lib=True)
    import omni_custom_ops
    import vllm_ascend.vllm_ascend_C  # noqa: F401

    fused = sw.source_fn(args.sink_source)
    torch.npu.set_device(0)
    props = torch.npu.get_device_properties(0)
    cores = tuple(int(getattr(props, name, 0) or 0) for name in ("cube_core_num", "vector_core_num"))
    if args.cores:
        check(
            all(a == 0 or a == b for a, b in zip(cores, args.cores)),
            "inconsistent core counts",
        )
        cores = tuple(args.cores)
    check(min(cores) > 0, "need --cores AIC AIV from device properties")
    result = {
        "torch_npu": str(torch_npu.__version__),
        "device": torch.npu.get_device_name(0),
        "cores": cores,
        "omni_custom_ops": str(omni_custom_ops.__file__),
        "baseline_sha256": sw.SINK_HASH,
        "checks": [],
    }
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        s = {k: static[k].npu() for k in ("kv", "rope", "sink", "pe", "wv", "vt", "ks", "rs", "mask")}
        x = {k: cases[0][k].npu() for k in ("positions", "q", "qr", "table")}

        def call(mode):
            pos = x["positions"]
            if mode == "base":
                ends = torch.arange(WIDTH, T + 1, WIDTH, device=pos.device, dtype=torch.int32)
                lens = (pos.view(-1, WIDTH)[:, -1].int() + 1).clamp_min(WIDTH).contiguous()
                out, m, z = torch.ops._C_ascend.npu_sparse_flash_attention(
                    query=x["q"],
                    key=s["kv"],
                    value=s["kv"],
                    sparse_indices=selected(pos),
                    scale_value=SCALE,
                    sparse_block_size=1,
                    block_table=x["table"],
                    actual_seq_lengths_query=ends,
                    actual_seq_lengths_kv=lens,
                    query_rope=x["qr"],
                    key_rope=s["rope"],
                    layout_query="TND",
                    layout_kv="PA_BSND",
                    sparse_mode=3,
                    attention_mode=2,
                    return_softmax_lse=True,
                )
                return fused(x["q"], x["qr"], s["sink"], s["pe"], SCALE, out, m, z, s["wv"], BF)
            ends = torch.arange(WIDTH, T + 1, WIDTH, device=pos.device, dtype=torch.int64)
            lens = (pos.view(-1, WIDTH)[:, -1] + 1).clamp_min(WIDTH).contiguous()
            out = fia(torch.ops.custom, s, x, ends, lens, cores)
            return (
                torch_npu.npu_transpose_batchmatmul(
                    out, s["vt"], perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2)
                )
                .reshape(T, H * V)
                .contiguous()
            )

        modes = ("base", "fia")
        graphs = {}
        for mode in modes:
            for _ in range(5):
                call(mode)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                output = call(mode)
            graphs[mode] = graph, output

        def pointers():
            return [t.data_ptr() for t in [*s.values(), *x.values(), *(y for _, y in graphs.values())]]

        addresses = pointers()
        controls = {}
        for i in (0, 0, 1, 0):
            for k, v in x.items():
                v.copy_(cases[i][k])
            snap = {}
            for mode, (graph, y) in graphs.items():
                eager = call(mode).cpu()
                graph.replay()
                got = y.cpu()
                check(not delta(eager, got)["changed"], "eager/replay " + mode)
                check(
                    not delta(controls.setdefault((mode, i), got), got)["changed"],
                    "repeat " + mode,
                )
                snap[mode] = got
            check(addresses == pointers(), "graph pointers")
            result["checks"].append(
                {
                    "case": i,
                    "base_vs_fia": delta(snap["base"], snap["fia"]),
                    "base_vs_oracle": delta(refs[i], snap["base"]),
                    "fia_vs_oracle": delta(refs[i], snap["fia"]),
                }
            )
        result["exact"] = all(not r["base_vs_fia"]["changed"] for r in result["checks"])
        # 仅防止明显错误进入微基准。模型精度和接受率需另验。
        result["timing_allowed"] = all(
            r[k]["relative_l2"] <= args.max_rel_l2
            for r in result["checks"]
            for k in ("base_vs_oracle", "fia_vs_oracle", "base_vs_fia")
        )
        if not result["timing_allowed"]:
            return result
        from omni_sweep import sweep

        result["sweep"] = sweep({k: lambda i, k=k: call(k) for k in modes}, stream, 4, 20)
        for graph, _ in graphs.values():
            for _ in range(8):
                graph.replay()
        torch.npu.synchronize()
        times = [{k: sw.timed(graphs[k][0], 32) for k in (modes[::-1] if i % 2 else modes)} for i in range(12)]
        result["us"] = times
        result["median_us"] = {k: statistics.median(t[k] for t in times) for k in modes}
        result["paired_delta_us"] = statistics.median(t["base"] - t["fia"] for t in times)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npu", type=int, choices=[0])
    p.add_argument("--sink-source", type=Path)
    p.add_argument("--cores", type=int, nargs=2, metavar=("AIC", "AIV"))
    p.add_argument("--max-rel-l2", type=float, default=0.02, help="仅为微基准计时前粗筛阈值")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if args.o and args.o.exists():
        p.error("output exists")
    torch.set_num_threads(1)
    with torch.inference_mode():
        s, cases = prepare()
        checks, refs = zip(*(cpu(s, c) for c in cases))
        report = {
            "torch": str(torch.__version__),
            "seed": 20261229,
            "synthetic": True,
            "cpu": checks,
            "q": [T, H, D],
            "rope": R,
            "window": W,
            "page": P,
            "sink": P,
            "kv_layout": "BnBsH",
            "max_rel_l2": args.max_rel_l2,
            "metadata_inside_graph": True,
        }
        if args.npu is not None:
            report["device"] = device(args, s, cases, refs)
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.o:
        with args.o.open("x") as f:
            f.write(text + "\n")
    print(text)
    if args.npu is not None and not report["device"]["timing_allowed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
