"""Aggregate device kernel durations per worker without stacking TP ranks."""

import csv
import sys
from collections import Counter
from pathlib import Path


def read(path):
    count, duration = Counter(), Counter()
    with path.open(encoding="utf-8-sig") as fp:
        records = csv.DictReader(fp)
        assert records.fieldnames
        columns = list(records.fieldnames)
        print(path, columns[:12])
        name = next((s for s in ("Type", "OP Type", "Op Type", "Name") if s in columns), None)
        elapsed = next((s for s in columns if s.lower().startswith("duration")), None)
        if not name or not elapsed or "us" not in elapsed:
            print("unknown columns")
            return
        for row in records:
            try:
                value = float(row[elapsed])
            except (ValueError, TypeError):
                continue
            count[row[name]] += 1
            duration[row[name]] += value
    total = sum(duration.values())
    print("total task time us", total)
    for kind, d in duration.most_common(20):
        print(f"{d / total:6.2%}  {d:10.2f} us  {count[kind]:6d}  {kind}")


if __name__ == "__main__":
    paths = sorted(Path(sys.argv[1]).rglob("kernel_details.csv"))
    if not paths:
        raise SystemExit("kernel_details.csv unavailable")
    for path in paths:
        read(path)
