"""Validate the closed-loop benchmark and split engine time by counters."""

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path


def metrics(path):
    totals = Counter()
    for row in path.read_text().splitlines():
        match = re.match(r"^vllm:([a-z_]+)\{.*\} (\S+)", row)
        if match:
            totals[match[1]] += float(match[2])
    return totals


def audit(root):
    data = json.loads((root / "pilot.json").read_text())
    n = data["completed"]
    assert data["failed"] == 0 and n in (16, 64)
    assert data["input_lens"] == data["output_lens"] == [8192] * n
    delta = metrics(root / "after")
    delta.subtract(metrics(root / "before"))
    print(root, "requests", n)
    for key in (
        "prompt_tokens_total",
        "generation_tokens_total",
        "prefix_cache_hits_total",
        "num_preemptions_total",
        "spec_decode_num_accepted_tokens_total",
        "spec_decode_num_draft_tokens_total",
    ):
        print(key, delta.get(key))
    for field in ("queue", "prefill", "decode"):
        metric = f"request_{field}_time_seconds"
        assert delta[metric + "_count"] == n
        print(field, "mean seconds", round(delta[metric + "_sum"] / n, 4))
    tpot = [(e - t) * 1000 / 8191 for e, t in zip(data["latencies"], data["ttfts"], strict=True)]
    assert abs(statistics.mean(tpot) - data["mean_tpot_ms"]) < 1e-5
    order = sorted(range(n), key=data["start_times"].__getitem__)
    for label, indices in [("initial", order[:8]), ("refills", order[8:])]:
        print(
            label,
            "count, mean TTFT s, mean TPOT ms",
            len(indices),
            round(statistics.mean(data["ttfts"][i] for i in indices), 4),
            round(statistics.mean(tpot[i] for i in indices), 4),
        )


for arg in sys.argv[1:]:
    audit(Path(arg))
