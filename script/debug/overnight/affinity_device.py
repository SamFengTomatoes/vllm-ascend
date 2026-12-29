"""TP4 BS8 MTP3 kernel_details.csv. Pass four *_rankN_* profiles, JSON on stdout.

Time boundaries are absolute integer ns. Graph transitions include graph-external
work. Their *_uncovered residual subtracts the union across *all* streams and is
not an attribution to host time. Four ranks describe the same decode interval.
"""

import csv
import itertools
import json
import statistics
import sys
from decimal import Decimal
from pathlib import Path
from typing import NamedTuple

AR = "hcom_allReduce_"
PRE = "HcPre"


class Event(NamedTuple):
    start: int
    end: int
    op: str
    model: str
    output: str
    is_main: bool


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ns(value):
    t = Decimal(value.strip()) * 1000
    require(t.is_finite() and t >= 0 and t == t.to_integral_value(), "invalid ns")
    return int(t)


def events(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            start = ns(row["Start Time(us)"])
            op = row["Type"].strip()
            shape = row["Input Shapes"].strip(' "\t').partition(";")[0]
            yield Event(
                start,
                start + ns(row["Duration(us)"]),
                op,
                row["Model ID"].strip(),
                row["Output Shapes"].strip(' "\t'),
                op == PRE and shape == "32,4,2560",
            )


def uncovered(rows, lo, hi):
    """Rows sorted by start. Clip concurrent work, including tasks at either edge."""
    require(lo <= hi, "backwards interval")
    cursor = lo
    gap = 0
    for e in rows:
        if e.start >= hi:
            break
        if e.end > cursor:
            gap += max(0, e.start - cursor)
            cursor = min(hi, e.end)
    return gap + hi - cursor


def analyze(rows, target, draft, next_start):
    """One complete interval. Each graph may also contain anonymous kernels."""

    def find(op, shape, after, reverse=False):
        seq = reversed(rows) if reverse else rows
        for e in seq:
            if e.op == op and e.start >= after and (not shape or e.output == shape):
                return e
        raise ValueError("missing " + op + " " + shape)

    start = rows[0].start
    packs = [e for e in rows if e.op == "Pack" and e.output == "8,3"]
    require(len(packs) == 1 and packs[0].model == draft, "BS8 MTP3 Pack")
    pack = packs[0]
    d = [e for e in rows if e.model == draft]
    first_draft = d[0].start
    end_draft = max(e.end for e in d)
    main = [e for e in rows if e.model == target and e.start < first_draft]
    nxt = [e for e in rows if e.model == target and e.start >= first_draft]
    require(main and nxt, "missing target graph")
    end_main = max(e.end for e in main)
    next_main = nxt[0].start
    require(
        start < end_main <= first_draft < end_draft <= next_main < next_start,
        "graph order",
    )
    require(
        sum(e.is_main for e in main) == 92 and sum(e.op == PRE for e in rows) == 92,
        "main HcPre",
    )
    require(
        sum(e.op == "GreaterEqual" and e.output == "32" for e in d) == 3,
        "draft embeddings",
    )
    require(
        sum(e.op == "GreaterEqual" and e.output == "32" for e in nxt) == 1,
        "target embedding",
    )
    require(
        sum(e.op == AR for e in rows) == 102
        and sum(e.op == AR for e in d) == 9
        and sum(e.op == AR for e in main) == 92
        and sum(e.op == AR for e in nxt) == 1,
        "TP4 AR counts",
    )
    fill = find("Fill", "1", pack.end)
    index = find("Index", "24", fill.end, reverse=True)
    clip = find("ClipByValueV2", "32", index.end)
    ar = find(AR, None, clip.end)
    require(
        end_draft <= fill.start and clip.end <= next_main <= ar.start and ar.model == target and ar.end <= next_start,
        "Pack/Fill/Index/Clip/AR order",
    )
    edges = {
        "step": (start, next_start),
        "pack_fill": (pack.end, fill.start),
        "index_clip": (index.end, clip.start),
        "clip_ar": (clip.end, ar.start),
        "to_draft": (end_main, first_draft),
        "after_draft": (end_draft, next_main),
        "draft": (first_draft, end_draft),
        "main_body": (start, end_main),
        "next_head": (next_main, next_start),
    }
    span = {}
    for key, (a, b) in edges.items():
        span[key] = (b - a) / 1e6
        span[key + "_uncovered"] = uncovered(rows, a, b) / 1e6
    times = {
        "start": start,
        "end": next_start,
        "main_end": end_main,
        "draft_start": first_draft,
        "draft_end": end_draft,
        "next_main_start": next_main,
    }
    for key, e in (
        ("pack", pack),
        ("fill", fill),
        ("index", index),
        ("clip", clip),
        ("ar", ar),
    ):
        times[key + "_start"] = e.start
        times[key + "_end"] = e.end
    return {"ns": times, "ms": span}


def summarize(steps):
    result = {}
    for key in steps[0]["ms"]:
        v = sorted(s["ms"][key] for s in steps)
        result[key] = {
            "count": len(v),
            "median_ms": statistics.median(v),
            "p95_ms": v[(95 * len(v) - 1) // 100],
            "mean_ms": round(statistics.mean(v), 7),
        }
    return result


def read(path):
    rows = sorted(events(path), key=lambda e: e.start)
    targets = {e.model for e in rows if e.is_main}
    drafts = {e.model for e in rows if e.op == "Pack" and e.output == "8,3"}
    require(
        len(targets) == len(drafts) == 1 and targets != drafts,
        "expected distinct target and draft graphs",
    )
    (target,) = targets
    (draft,) = drafts
    require(
        not {target, draft}.intersection({"", "N/A", "4294967295", "-1"}),
        "missing graph IDs",
    )
    # A pack separates two consecutive sets of 92 target markers. Counting
    # backwards from this fence avoids shifting the phase after a partial head.
    groups = [[]]
    for j, e in enumerate(rows):
        if e.op == "Pack" and e.model == draft:
            require(e.output == "8,3", "non-BS8 Pack")
            groups.append([])
        elif e.op == PRE:
            require(e.is_main and e.model == target, "mixed HcPre shapes")
            groups[-1].append(j)
    counts = [len(g) for g in groups]
    require(max(counts) <= 92 and all(n == 92 for n in counts[1:-1]), "broken HcPre run")
    steps = []
    for before, after in itertools.pairwise(groups):
        if len(before) < 92 or not after:
            continue
        lo, hi = before[0], after[0]
        steps.append(analyze(rows[lo:hi], target, draft, rows[hi].start))
    require(steps, "no complete BS8 MTP3 intervals")
    return {
        "counts": {
            "kernels": len(rows),
            "packs": len(groups) - 1,
            "hcpre": sum(counts),
            "hcpre_by_run": counts,
            "steps": len(steps),
        },
        "summary": summarize(steps),
        "steps": steps,
    }


def rank(path):
    ids = [
        int(field[4:])
        for part in path.parent.parts
        for field in part.split("_")
        if field.startswith("rank") and field[4:].isascii() and field[4:].isdigit()
    ]
    require(len(ids) == 1 and ids[0] in range(4), "expect one rank 0..3 per path")
    return ids[0]


def pair(cards):
    # Use the next embedding all-reduce as a shared clock witness. A cropped
    # first or last step may be present on only a subset of ranks.
    groups = [c["steps"] for c in cards]
    pos = [0] * 4
    matched = []
    while all(i < len(g) for i, g in zip(pos, groups)):
        times = [g[i]["ns"] for i, g in zip(pos, groups)]
        last = max(t["ar_start"] for t in times)
        end = min(t["ar_end"] for t in times)
        if last >= end:
            for k, t in enumerate(times):
                if t["ar_end"] <= last:
                    pos[k] += 1
            continue
        require(
            not matched or all(a + 1 == b for a, b in zip(matched[-1], pos)),
            "interior rank mismatch",
        )
        matched.append(pos.copy())
        pos = [i + 1 for i in pos]
    require(matched, "no simultaneous four-rank embedding AR, check capture and clocks")
    return matched


def report(paths):
    files = [Path(p) for p in paths]
    require(
        len(files) == 4 and {rank(p) for p in files} == set(range(4)),
        "four distinct rank profiles required",
    )
    cards = [read(p) for p in sorted(files, key=rank)]
    pairs = pair(cards)
    selected = [cards[k]["steps"][i] for ids in pairs for k, i in enumerate(ids)]
    return {
        "counts": {
            "ranks": 4,
            "steps_by_rank": [c["counts"]["steps"] for c in cards],
            "paired_steps": len(pairs),
            "paired_rank_steps": len(selected),
        },
        "paired_step_indices": pairs,
        "summary": summarize(selected),
        "ranks": cards,
        "scope": "BS8 MTP3. Summary pools paired rank-steps, not independent samples. Nearest-rank p95. "
        "Absolute ns. Uncovered excludes the union of all recorded tasks. Subintervals overlap.",
    }


if __name__ == "__main__":
    print(json.dumps(report(sys.argv[1:]), allow_nan=False, indent=2))
