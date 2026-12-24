"""Read progress for a synthetic benchmark without contacting the API."""

import re
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
start = None
first = {}
totals = defaultdict(float)
peak = defaultdict(float)
stamp = 0
matches = re.compile(r"^vllm:([a-z_]+)\{")
for row in (root / "window").open():
    if not row.startswith("vllm:"):
        try:
            stamp = float(row)
        except ValueError:
            continue
        if start is None:
            start = stamp
        for key, value in totals.items():
            first.setdefault(key, value)
            peak[key] = max(peak[key], value)
        last = totals
        totals = defaultdict(float)
    else:
        field = matches.match(row)
        if field:
            totals[field[1]] += float(row.split()[-1])
print("elapsed including setup and warmup", round(stamp - start, 1))
for k in ["num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"]:
    print(k, "now", round(last[k], 4), "peak", round(peak[k], 4))
for k in [
    "prompt_tokens_total",
    "generation_tokens_total",
    "prefix_cache_hits_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
]:
    print(k, int(last[k] - first.get(k, 0)))
