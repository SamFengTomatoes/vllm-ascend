"""Separate simultaneous streaming from prompt ingestion using client timestamps."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def steady(folder):
    fields = [
        "prompt_tokens_total",
        "generation_tokens_total",
        "num_requests_running",
        "num_requests_waiting",
    ]
    samples = []
    for line in (Path(folder) / "window").open():
        if line[0].isdigit():
            samples.append((float(line), Counter()))
        elif line.startswith("vllm:"):
            key = line[5:].split("{")[0]
            if key in fields:
                samples[-1][1][key] += float(line.split()[-1])
    seconds = tokens = 0
    initial = prompt = last = generated = 0
    start = None
    for t, row in samples + [(0, {})]:
        eligible = all(key in row for key in fields) and row[fields[2]] == 8 and row[fields[3]] == 0
        if start is not None and (not eligible or row[fields[0]] != prompt):
            if last - start > 50:
                seconds += last - start
                tokens += generated - initial
            start = None
        if eligible:
            if start is None:
                start, initial, prompt = t, row[fields[1]], row[fields[0]]
            last, generated = t, row[fields[1]]
    if tokens:
        print(
            "steady seconds, tokens, token/s, implied ms/token per stream",
            round(seconds, 2),
            int(tokens),
            round(tokens / seconds, 2),
            round(8000 * seconds / tokens, 2),
        )


def analyze(folder):
    data = json.loads((Path(folder) / "pilot.json").read_text())
    starts = sorted(data["start_times"])
    ends = sorted(t + length for t, length in zip(data["start_times"], data["latencies"], strict=True))
    gaps = [(t - e) * 1000 for t, e in zip(starts[8:], ends[:-8], strict=True)]
    if gaps:
        assert min(gaps) >= 0
        span = ends[-1] - starts[0]
        full = sum(max(0.0, end - begin) for begin, end in zip(starts[7:], ends))
        print(
            "refills, min/median/max delay ms",
            len(gaps),
            *(round(x, 3) for x in [min(gaps), statistics.median(gaps), max(gaps)]),
        )
        print(
            "duration, full 8 seconds, average in flight, drain seconds",
            *(
                round(x, 3)
                for x in [
                    span,
                    full,
                    sum(data["latencies"]) / span,
                    ends[-1] - ends[-8],
                ]
            ),
        )
    first = [t + d for t, d in zip(data["start_times"], data["ttfts"])]
    last = [t + d for t, d in zip(data["start_times"], data["latencies"])]
    events = sorted([(t, 1) for t in first] + [(t, -1) for t in last])
    active = peak = 0
    previous = 0.0
    windows = []
    for t, change in events:
        if active == 8:
            windows.append((previous, t))
        active += change
        peak = max(peak, active)
        previous = t
    print(folder, "max streams after TTFT", peak)
    print(
        "per-request TPOT ms in order of first response",
        [
            round((last[i] - first[i]) * 1000 / (data["output_lens"][i] - 1), 2)
            for i in sorted(range(len(first)), key=first.__getitem__)
        ],
    )
    print(
        "spec accepted / drafted",
        data["spec_decode_accepted_tokens"],
        data["spec_decode_draft_tokens"],
    )
    for begin, end in windows:
        if end - begin < 5:
            continue
        intervals = []
        for start, delays in zip(first, data["itls"]):
            t = start
            for delta in delays:
                if t >= begin and t + delta <= end:
                    intervals.append(delta * 1000)
                t += delta
        if intervals:
            print(
                "8-stream seconds, SSE gaps count, mean/median ms",
                round(end - begin, 2),
                len(intervals),
                round(statistics.mean(intervals), 2),
                round(statistics.median(intervals), 2),
            )
    texts = data.get("generated_texts") or []
    repeated = sum(len(t) >= 512 and t[-256:] in t[:-256] for t in texts)
    print("repeated final 256 characters elsewhere", repeated, "/", len(texts))


for folder in sys.argv[1:]:
    analyze(folder)
    steady(folder)
