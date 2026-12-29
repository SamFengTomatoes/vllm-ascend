"""筛选同步 TP4 combo-both 标记。只按 wall ns 分窗，所有耗时用 monotonic ns。

python3 -B affinity_host.py MARKS LEFT_NS RIGHT_NS > report.json
raw_ns 每个 host 的下标对齐同一次 schedule。合并多轮先拼接每步列表，
再按指标展平并除 1e6 调用 gap_host.stat，不能对各轮分位数做平均。
"""

import argparse
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from gap_host import RECORD, stat

HOSTS = ("core", "rank0", "rank1", "rank2", "rank3")
EDGES = (
    ("execute.wait", "execute.ready"),
    ("take.end", "next.schedule"),
    ("schedule.begin", "execute.sent"),
    ("take.end", "draft.update.end"),
    ("sample.end", "take.begin"),
    ("worker.enter", "fill.begin"),
    ("index.end", "clamp.begin"),
    ("index.end", "metadata.begin"),
    ("metadata.end", "clamp.begin"),
    ("clamp.end", "forward.begin"),
    ("event.wait.end", "worker.take.end"),
    ("event.wait.end", "next.worker"),
    ("event.wait.end", "next.fill"),
    ("d2h.recorded", "event.wait.end"),
)


def read_window(path, left, right):
    """只保留窗口内事件。打开中的 mmap 尾部为 0，避免读入整份预留空间。"""
    capacity, tail = divmod(path.stat().st_size, RECORD.size)
    events = []
    roles = set()
    warnings = []
    if tail:
        warnings.append("partial_record")
    used = 0
    prev_wall = prev_mono = 0
    with path.open("rb", buffering=1024 * 1024) as f:
        for _ in range(capacity):
            buf = f.read(RECORD.size)
            if len(buf) != RECORD.size:
                warnings.append("short_read")
                break
            wall, mono, value, label = RECORD.unpack(buf)
            if not wall:
                break
            if wall < prev_wall or mono < prev_mono:
                raise ValueError("clock regression in marker stream")
            prev_wall, prev_mono = wall, mono
            used += 1
            if not left <= wall < right:
                continue
            name = label.rstrip(b"\0").decode("ascii")
            if not name or not mono:
                warnings.append("incomplete_record")
                break
            if name == "worker.enter":
                roles.add(f"rank{value}")
            if name == "schedule.begin":
                roles.add("core")
            events.append((mono, name, value))
    if used == capacity:
        warnings.append("capacity_reached")
    if len(roles) > 1 or roles.difference(HOSTS):
        raise ValueError("conflicting roles or unexpected rank")
    return (
        next(iter(roles), None),
        events,
        {
            "capacity": capacity,
            "used": used,
            "in_window": len(events),
            "last_before_right": prev_wall < right,
            "warnings": warnings,
        },
    )


def grouped(events, anchors):
    buckets = [[] for _ in anchors]
    for e in events:
        i = bisect_right(anchors, e[0]) - 1
        if i >= 0:
            buckets[i].append(e)
    return buckets


def classify(events, host):
    """一个同步调度周期里必须只有一次该 rank 的执行，两个 replay 分别对应 target 和 draft。"""
    names = Counter(k for _, k, _ in events)
    vals = {k: v for _, k, v in events}
    if host == "core":
        if names["schedule.begin"] != 1 or names["schedule.end"] != 1 or names["take.end"] != 1:
            return "incomplete"
        return "bs8" if vals["schedule.end"] == 32 else "other_batch"
    if names["worker.enter"] != 1 or not events or events[0][1] != "worker.enter":
        return "unaligned"
    if vals.get("prep.begin") != 32 or vals.get("metadata.begin") != 8:
        return "other_batch"
    if names["replay.begin"] != 2 or names["replay.end"] != 2:
        return "not_two_replays"
    required = (
        "prep.begin",
        "metadata.begin",
        "metadata.end",
        "index.end",
        "fill.begin",
        "inputs.begin",
        "inputs.end",
        "clamp.begin",
        "worker.take.end",
        "event.wait.begin",
        "event.wait.end",
    )
    if any(names[k] != 1 for k in required):
        return "incomplete"
    return "bs8"


def measure(events, following, host):
    live = {}
    values = defaultdict(list)
    times = {}
    for t, k, _ in events:
        times[k] = t
        if k.endswith(".begin"):
            live[k[:-6]] = t
        elif k.endswith(".end") and k[:-4] in live:
            values[k[:-4]].append(t - live.pop(k[:-4]))
    values["iteration"].append(following[0][0] - events[0][0])
    if host == "core":
        times["next.schedule"] = following[0][0]
    else:
        times["next.worker"] = following[0][0]
        times["next.fill"] = next(t for t, k, _ in following if k == "fill.begin")
    for a, b in EDGES:
        if a in times and b in times:
            if times[b] < times[a]:
                raise ValueError(f"marker order: {a} -> {b}")
            values[f"{a}->{b}"].append(times[b] - times[a])
    return dict(values)


def summarize(rows):
    by = defaultdict(list)
    for row in rows:
        for name, samples in row.items():
            by[name].extend(n / 1e6 for n in samples)
    return {k: stat(v) for k, v in sorted(by.items())}


def analyze(root, left, right):
    if left < 0 or left >= right:
        raise ValueError("need 0 <= LEFT_NS < RIGHT_NS")
    streams = {}
    coverage = {}
    warnings = []
    ignored = 0
    for path in sorted(root.glob("gap-*.bin")):
        host, events, info = read_window(path, left, right)
        warnings.extend(f"{host or 'unknown'}:{w}" for w in info["warnings"])
        if host is None:
            ignored += 1
            continue
        if host in streams:
            raise ValueError("multiple streams for " + host)
        coverage[host] = info
        streams[host] = events
    anchors = [t for t, k, _ in streams.get("core", []) if k == "schedule.begin"]
    if len(set(anchors)) != len(anchors):
        raise ValueError("duplicate schedule timestamp")
    steps = {}
    valid = [True] * len(anchors)
    for h in HOSTS:
        if h not in streams:
            warnings.append(h + ":missing_in_window")
            coverage[h] = {"in_window": 0}
        steps[h] = grouped(streams.get(h, []), anchors)
        labels = [classify(e, h) for e in steps[h]]
        coverage[h]["cycles"] = dict(Counter(labels))
        valid = [a and b == "bs8" for a, b in zip(valid, labels)]
    keep = [i for i in range(1, len(valid) - 1) if all(valid[i - 1 : i + 2])]
    if not keep:
        warnings.append("no_steady_triplets")
    raw = {h: [measure(steps[h][i], steps[h][i + 1], h) for i in keep] for h in HOSTS}
    return {
        "units": "n, mean, median, p95, max (ms)",
        "window_wall_ns": [left, right],
        "selection": "[left,right), TP4, three adjacent BS8 steps, 32 tokens, 2 replays/rank",
        "host_only": {
            "pack_to_fill_proxy": "event.wait.end->next.fill after D2H sync, before fill submission",
            "index_to_clip_proxy": "index.end->clamp.begin measures host submission gap",
            "limits": "Host markers only. No device timestamps. Intervals overlap.",
        },
        "schedule_cycles": len(anchors),
        "matched_bs8": sum(valid),
        "steady_steps": len(keep),
        "ignored_streams": ignored,
        "warnings": warnings,
        "coverage": coverage,
        "hosts": {h: summarize(rows) for h, rows in raw.items()},
        "raw_ns": raw,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("marks", type=Path)
    p.add_argument("left_ns", type=int)
    p.add_argument("right_ns", type=int)
    args = p.parse_args()
    print(json.dumps(analyze(args.marks, args.left_ns, args.right_ns), allow_nan=False))
