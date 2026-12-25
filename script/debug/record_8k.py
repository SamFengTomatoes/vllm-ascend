# SPDX-License-Identifier: Apache-2.0
"""Persist one immutable run ID per experiment, plus searchable Markdown and CSV."""

import argparse
import csv
import fcntl
import io
import json
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

RUN = re.compile(r"novel-(dev|formal)\.[A-Za-z0-9]+")
SHA = re.compile(r"[0-9a-f]{40}")


def opt(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        if i + 1 < len(argv):
            return argv[i + 1]
    return ""


def read(path):
    return path.read_text() if path.is_file() else ""


def read_json(path, default):
    try:
        return json.loads(read(path))
    except ValueError:
        return default


def load_run(root):
    """Read only saved metadata. Never copy prompts or generated text to the ledger."""
    match = RUN.fullmatch(root.name)
    if not match:
        raise ValueError(f"Unexpected run directory {root}")
    s = read_json(root / "summary.json", {})
    cmd = read_json(root / "command.json", [])
    manifest = read_json(root / "manifest.json", {})
    launch = read(root / "launch").strip()
    flags = launch.split()
    extra = json.loads(opt(flags, "--additional-config") or "{}")
    sink = extra.get("openpangu_fuse_sink")
    version_lines = read(root / "versions").splitlines()
    shas = [v for v in version_lines if SHA.fullmatch(v)]
    n = 16 if match[1] == "dev" else 64
    done = 0
    if (root / "responses.jsonl").is_file():
        with (root / "responses.jsonl").open() as stream:
            for line in stream:
                try:
                    done += int(json.loads(line)["success"])
                except (ValueError, KeyError):
                    break
    valid = (
        done == n == s.get("requests")
        and s.get("counters_match")
        and s.get("server_tokens") == [8192 * n] * 2
        and s.get("peak") == 8
        and opt(cmd, "--num-prompts") == str(n)
        and opt(cmd, "--max-concurrency") == "8"
        and opt(cmd, "--custom-output-len") == "8192"
        and opt(cmd, "--request-rate") == "inf"
        and len(shas) >= (3 if sink else 2)
        and bool(manifest.get("dataset_sha256"))
    )
    if not valid or s.get("verdict") not in ("PASS", "FAIL", "REVIEW"):
        s["verdict"] = "INVALID" if s else "INCOMPLETE"
    # Use the service launch snapshot, not the import time, for historical runs.
    source = root / "launch" if (root / "launch").exists() else root
    stamp = datetime.fromtimestamp(source.stat().st_mtime, tz=UTC)
    timings = read(root / "engine_times.txt")
    metrics = {}
    for name, value in re.findall(r"^(queue|prefill|decode) mean seconds ([\d.]+)", timings, re.M):
        metrics[name] = float(value)
    return dict(
        run=root.name,
        utc=stamp.isoformat(timespec="seconds"),
        count=n,
        completed=done,
        summary=s,
        engine_s=metrics,
        launch=launch,
        command=cmd,
        revisions=shas,
        version=version_lines[-1] if version_lines and re.match(r"^\d+\.\d+", version_lines[-1]) else "",
        dataset=manifest.get("dataset_sha256", ""),
        tokenizer=manifest.get("tokenizer_sha256", ""),
        samples=[r["sample"] for r in manifest.get("rows", [])[:n]],
        checksums=read(root / "checksums").splitlines(),
        note=read(root / "experiment.txt").strip(),
        devices=read(root / "devices.txt").strip(),
        evidence=read(root / "sink_paths.txt").splitlines(),
    )


def fields(record):
    s = record["summary"]
    cmd = record["command"]
    f = record["launch"].split()
    v = record["revisions"] + ["", "", ""]
    extra = json.loads(opt(f, "--additional-config") or "{}")
    graph = json.loads(opt(f, "--compilation-config") or "{}")
    spec = json.loads(opt(f, "--speculative-config") or "{}")
    enabled = extra.get("openpangu_fuse_sink", False)
    model = opt(f, "serve")
    return {
        "运行": record["run"],
        "UTC": record["utc"],
        "状态": s["verdict"],
        "成功/计划": f"{record['completed']}/{record['count']}",
        "融合": ("开" if enabled else "关") if f else "",
        "TTFT ms": s.get("mean_ttft_ms"),
        "TPOT ms": s.get("mean_tpot_ms"),
        "输出 tok/s": s.get("output_throughput"),
        "接受率 %": s.get("acceptance_rate"),
        "尾循环": len(s["repeated_tail_samples"]) if "repeated_tail_samples" in s else None,
        "TTFT P95": s.get("p95_ttft_ms"),
        "TTFT P99": s.get("p99_ttft_ms"),
        "TPOT P95": s.get("p95_tpot_ms"),
        "TPOT P99": s.get("p99_tpot_ms"),
        "排队 s": record["engine_s"].get("queue"),
        "预填 s": record["engine_s"].get("prefill"),
        "峰值在途": s.get("peak"),
        "抢占": s.get("preemptions"),
        "命中 token": s.get("cache_hits"),
        "卡号": record["devices"],
        "TP": opt(f, "--tensor-parallel-size"),
        "DP": opt(f, "--data-parallel-size"),
        "EP": "开" if "--enable-expert-parallel" in f else "关",
        "上下文": opt(f, "--max-model-len"),
        "显存利用率": opt(f, "--gpu-memory-utilization"),
        "预算": opt(f, "--max-num-batched-tokens"),
        "满批块表合并配置": "开" if extra.get("openpangu_pack_block_tables") else "关" if f else "",
        "分块": "开" if "--enable-chunked-prefill" in f else "关",
        "异步": "关" if "--no-async-scheduling" in f else "开" if "--async-scheduling" in f else "默认",
        "KV写入": extra.get("openpangu_kv_store", "legacy" if f else ""),
        "前缀": "关" if "--no-enable-prefix-caching" in f else "开" if "--enable-prefix-caching" in f else "默认",
        "图": graph.get("cudagraph_mode", ""),
        "图尺寸": ",".join(map(str, graph.get("cudagraph_capture_sizes", []))),
        "MTP": spec.get("num_speculative_tokens"),
        "并发": opt(cmd, "--max-concurrency"),
        "输入/输出": "8192/8192" if s["verdict"] in ("PASS", "FAIL", "REVIEW") else "待核实",
        "温度": opt(cmd, "--temperature"),
        "忽略 EOS": "--ignore-eos" in cmd,
        "种子": opt(cmd, "--seed"),
        "端口": opt(f, "--port"),
        "模型": model,
        "数据 SHA256": record["dataset"],
        "vLLM": v[0],
        "Ascend 推理": v[2] if enabled else v[1],
        "Ascend 压测": v[1],
        "备注": record["note"],
    }


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def render(dest, records):
    records = sorted(records, key=lambda x: (x["utc"], x["run"]))
    rows = [fields(r) for r in records]
    if not rows:
        raise ValueError("No records")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v) for k, v in row.items()}
        )
    write_atomic(dest / "PERFORMANCE.csv", "\ufeff" + buf.getvalue())
    doc = [
        "# openPangu 2.0 Flash 性能复盘",
        "",
        "[下载完整参数表](PERFORMANCE.csv) · 时间为 UTC。点击运行编号可查启动命令、样本、完整提交和原始结果校验值。",
        "",
        "四卡 910B4，W4A8，中文小说续写。BS8 闭环，8192 输入与 8192 输出，开发 16 条，正式 64 条。"
        "全程平均 TTFT ≤ 1500 ms 且 TPOT ≤ 14 ms 才达标。尾段循环单独记录。",
        "",
        "FAIL 表示测量完成但未达标。INVALID 和 INCOMPLETE 不用于比较。融合列记录启动开关，实际命中见备注和归档。",
        "",
    ]
    for title, cols in [
        ("结果", "融合 状态 成功/计划 TTFT_ms TPOT_ms 输出_tok/s 接受率_% 尾循环"),
        ("分位数与排队", "TTFT_P95 TTFT_P99 TPOT_P95 TPOT_P99 排队_s 预填_s 峰值在途 抢占 命中_token"),
        ("服务参数", "卡号 TP DP EP 上下文 显存利用率 预算 分块 异步 KV写入 前缀 MTP 图尺寸 满批块表合并配置"),
        ("版本与备注", "UTC 端口 vLLM Ascend_推理 Ascend_压测 数据_SHA256 备注"),
    ]:
        names = ["运行"] + [c.replace("_", " ") for c in cols.split()]
        doc.extend(["## " + title, "", "| " + " | ".join(names) + " |", "|" + "---|" * len(names)])
        for row in rows:
            cells = []
            for key in names:
                val = row[key]
                if key == "运行":
                    val = f"[{val.split('.')[-1]}](records/{val}.json)"
                elif key in ("vLLM", "Ascend 推理", "Ascend 压测", "数据 SHA256"):
                    val = val[:10]
                elif isinstance(val, float):
                    val = f"{val:.2f}"
                cells.append("—" if val is None or val == "" else str(val).replace("|", "\\|").replace("\n", " "))
            doc.append("| " + " | ".join(cells) + " |")
        doc.append("")
    doc.append(
        "TTFT 与 TPOT 分位数单位均为毫秒。每轮原始目录为 /project/logs/ 加完整运行编号。"
        "性能表按运行编号去重，由 record_8k.py 生成。"
    )
    write_atomic(dest / "PERFORMANCE.md", "\n".join(doc) + "\n")


def update(dest, records):
    folder = dest / "records"
    folder.mkdir(parents=True, exist_ok=True)
    with (dest / ".ledger.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for record in records:
            if not RUN.fullmatch(record["run"]):
                raise ValueError("Invalid ID")
            fields(record)
            path = folder / (record["run"] + ".json")
            if path.exists():
                old = json.loads(path.read_text())
                if old["summary"]["verdict"] in ("PASS", "FAIL", "REVIEW"):
                    if any(old[k] != record[k] for k in ("summary", "revisions", "dataset", "launch", "checksums")):
                        raise ValueError(f"Conflicting result {path}")
                    record = {
                        **record,
                        **{k: old[k] for k in ("note", "devices", "evidence", "engine_s") if not record[k]},
                    }
            write_atomic(path, json.dumps(record, ensure_ascii=False) + "\n")
        render(dest, [json.loads(p.read_text()) for p in folder.glob("novel-*.json")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("/project/logs/novel-8k-history"))
    args = parser.parse_args()
    update(args.dest, [load_run(p) for p in args.runs])
