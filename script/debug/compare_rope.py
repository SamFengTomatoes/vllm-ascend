"""Summarize paired short graph traces on the project host. No NPU access."""

import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def kernels(p):
    with p.open() as f:
        data = csv.DictReader(f)
        assert len(data.fieldnames) > 20
        rows = list(data)
    for gid, n in Counter(x["Model ID"] for x in rows).most_common():
        rs = [x for x in rows if x["Model ID"] == gid]
        times = sorted(float(x["Start Time(us)"]) / 1000 for x in rs if x["Type"] == "HcPre")
        sfa = sum(x["Type"] == "SparseFlashAttention" for x in rs)
        if not sfa:
            continue
        counts = Counter(x["Type"] for x in rs)
        print(
            "model",
            gid,
            "tasks",
            n,
            "total duration ms",
            round(sum(float(x["Duration(us)"]) for x in rs) / 1000, 3),
            "SFA",
            sfa,
        )
        print(
            "ops",
            {
                k: v
                for k, v in counts.items()
                if k in ("Cos", "Sin", "Mul", "HcPre", "LightningIndexer") or "rotary" in k.lower()
            },
        )
        if len(times) >= 92:
            spans = [times[i + 91] - times[i] for i in range(0, len(times) - 91, 92)]
            gaps = [times[i + 92] - times[i] for i in range(0, len(times) - 92, 92)]
            print(
                "span ms",
                [round(x, 3) for x in spans],
                "median",
                round(statistics.median(spans), 3),
                "interval ms",
                [round(x, 3) for x in gaps],
            )


def group(tag):
    lines = Path("logs/bs8-prof" + tag + ".log").read_text().splitlines()
    outputs = [json.loads(x.split(" ", 3)[3])["token_ids"] for x in lines if x.startswith("output ")]
    assert list(map(len, outputs)) == [8] + 8 * [256]
    traces = [Path(x.split()[1].removeprefix("/project/")) for x in lines if x.startswith("trace ") and "rank0_" in x]
    assert len(traces) == 2
    for mode, folder in zip(("prefill", "decode"), traces):
        print(mode, folder)
        kernels(folder / "ASCEND_PROFILER_OUTPUT/kernel_details.csv")
    nl = Path("logs/natural" + tag + ".jsonl")
    questions = {r["i"]: r["tokens"] for r in map(json.loads, nl.read_text().splitlines()) if "i" in r}
    print(
        "prefix",
        hashlib.sha256(Path("logs/prefix" + tag + ".log").read_bytes()).hexdigest(),
    )
    return outputs[1:], [questions[i] for i in range(8)]


def main():
    first, second = map(group, sys.argv[1:])
    for k, a, b in zip(["random", "natural"], first, second):
        print(k, "identical", sum(x == y for x, y in zip(a, b)), "/ 8")
        print(
            "first mismatch",
            [
                next(
                    (i for i, (u, v) in enumerate(zip(x, y)) if u != v),
                    None if x == y else min(len(x), len(y)),
                )
                for x, y in zip(a, b)
            ],
        )


if __name__ == "__main__":
    main()
