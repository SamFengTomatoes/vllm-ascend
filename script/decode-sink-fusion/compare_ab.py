# -*- coding: utf-8 -*-
"""Compare two vllm bench serve result files (pilot.json): metrics and generated text."""
import json
import sys

a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
keys = ("completed", "failed", "mean_ttft_ms", "p95_ttft_ms", "mean_tpot_ms", "p95_tpot_ms", "p99_tpot_ms", "mean_itl_ms", "p95_itl_ms", "output_throughput", "request_throughput", "duration")
print(f"{'metric':22s} {'baseline':>14s} {'fused':>14s} {'change':>9s}")
for k in keys:
    x, y = a.get(k), b.get(k)
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        change = f"{100 * (y - x) / x:+8.1f}%" if x else "      n/a"
        print(f"{k:22s} {x:14.3f} {y:14.3f} {change}")

ta, tb = a["generated_texts"], b["generated_texts"]
same = sum(1 for x, y in zip(ta, tb, strict=True) if x == y)
print(f"\ngenerated texts identical: {same}/{len(ta)}")
for i, (x, y) in enumerate(zip(ta, tb, strict=True)):
    if x != y:
        n = next((j for j, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
        print(f"  request {i}: first difference at character {n} of {len(x)}/{len(y)}; output lens {a['output_lens'][i]} vs {b['output_lens'][i]}")
if len(sys.argv) > 3:
    print(f"\nbaseline sample: {ta[0][:120]!r}")
