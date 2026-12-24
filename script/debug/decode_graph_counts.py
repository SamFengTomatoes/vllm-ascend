"""Aggregate target graph dispatch records in a selected service log interval."""

import argparse
from collections import Counter
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("log", type=Path)
parser.add_argument("--begin", type=int, default=1, help="first line, inclusive")
parser.add_argument("--end", type=int, help="last line, inclusive")
args = parser.parse_args()
sizes, modes = Counter(), Counter()
for i, line in enumerate(args.log.open(newline="\n"), 1):
    if i < args.begin or (args.end and i > args.end) or "cuda_graph.py:" not in line:
        continue
    fields = [s.strip() for s in line.split("|")]
    if len(fields) != 7 or not fields[1].isdigit():
        continue
    actual, padded, extra = map(int, fields[1:4])
    mode, count = fields[4], int(fields[5])
    assert padded - actual == extra
    modes[mode] += count
    sizes[(mode, actual, padded)] += count

if not modes:
    raise SystemExit("No dispatch rows in selected log interval")
for (mode, actual, padded), count in sorted(sizes.items()):
    print(mode, actual, "->", padded, count)
print("steps", dict(modes))
print("FULL fraction by steps", round(modes["FULL"] / sum(modes.values()), 5))
