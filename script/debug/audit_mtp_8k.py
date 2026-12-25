# SPDX-License-Identifier: Apache-2.0
"""Cross-check MTP3 counters against the CLI and inspect continuation loops."""

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

from accept_8k import LENGTH, lines, repeated_tail, require


def snapshot(text):
    values = Counter()
    for line in text.splitlines():
        match = re.match(r"^vllm:(generation_tokens|spec_decode_num_\w+)_total\{(.*)\} (\S+)", line)
        if not match:
            continue
        name, labels, value = match.groups()
        key = name.removeprefix("spec_decode_num_")
        if key == "accepted_tokens_per_pos":
            pos = re.search(r'position="([0-2])"', labels)
            require(pos, "unexpected MTP3 position")
            key = "pos" + pos[1]
        count = float(value)
        require(count.is_integer() and count >= 0, "bad counter")
        values[key] += int(count)
    required = {"generation_tokens", "drafts", "draft_tokens", "accepted_tokens", "pos0", "pos1", "pos2"}
    require(required <= values.keys(), "incomplete MTP3 snapshot")
    return values


def interval(first, last):
    counts = last.copy()
    counts.subtract(first)
    accepted, tokens, drafts = (counts[k] for k in ("accepted_tokens", "draft_tokens", "drafts"))
    pos = [counts[f"pos{i}"] for i in range(3)]
    require(min(counts.values()) >= 0 and 0 < tokens <= 3 * drafts, "reset or invalid draft count")
    require(sum(pos) == accepted <= tokens and drafts >= pos[0] >= pos[1] >= pos[2], "position mismatch")
    return dict(
        generated=counts["generation_tokens"],
        drafted=tokens,
        accepted=accepted,
        drafts=drafts,
        accepted_by_position=pos,
        per_position_pct=[100 * n / drafts for n in pos],
        acceptance_pct=100 * accepted / tokens,
        mean_length=1 + accepted / drafts,
    )


def quarters(start, end, window):
    # Split the aggregate generation stream at observed samples, never
    # attribute engine-wide counters to a particular request.
    total = end["generation_tokens"] - start["generation_tokens"]
    points = [start]
    previous = start
    for record in re.split(r"(?m)^\d+\.\d+$", window):
        if not record.strip() or "missing" in record:
            continue
        current = snapshot(record)
        require(all(current[k] >= previous[k] for k in previous), "counter decreased")
        previous = current
        if len(points) < 4 and (current["generation_tokens"] - start["generation_tokens"]) * 4 >= len(points) * total:
            points.append(current)
    require(len(points) == 4, "window samples missing")
    points.append(end)
    return [interval(a, b) for a, b in zip(points[:-1], points[1:], strict=True)]


def duplicate_32(text):
    """Fraction of overlapping 32-character spans seen earlier in the same slice."""
    n = len(text) - 31
    if n <= 0:
        return None
    return 1 - len({text[i : i + 32] for i in range(n)}) / n


def analyse(root):
    d = json.loads((root / "pilot.json").read_text())
    start, end = (snapshot((root / name).read_text()) for name in ("before", "after"))
    report = interval(start, end)
    require(d["completed"] in (16, 64) and d["failed"] == 0, "incomplete benchmark")
    require(report["generated"] == LENGTH * d["completed"], "server generation mismatch")
    for field, key in (("accepted", "accepted_tokens"), ("drafted", "draft_tokens"), ("drafts", "num_drafts")):
        require(report[field] == d["spec_decode_" + key], f"CLI mismatch: {field}")
    require(math.isclose(report["acceptance_pct"], d["spec_decode_acceptance_rate"]), "CLI rate mismatch")
    require(math.isclose(report["mean_length"], d["spec_decode_acceptance_length"]), "CLI length mismatch")
    for pct, ratio in zip(report["per_position_pct"], d["spec_decode_per_position_acceptance_rates"], strict=True):
        require(math.isclose(pct / 100, ratio), "CLI position mismatch")
    report["output_quarters"] = quarters(start, end, (root / "window").read_text())
    rows = sorted(lines(root / "responses.jsonl"), key=lambda r: r["index"])
    require([row["index"] for row in rows] == list(range(d["completed"])), "incomplete response log")
    records = []
    for row, text in zip(rows, d["generated_texts"], strict=True):
        require(text and row["text"] == text, "text differs from CLI")
        records.append(
            dict(
                sample=row["sample"],
                characters=len(text),
                exact_tail_loop=repeated_tail(text.rstrip()),
                duplicate_32=duplicate_32(text),
                first_2048=duplicate_32(text[:2048]),
                last_2048=duplicate_32(text[-2048:]),
            )
        )
    report["texts"] = records
    report["unique_outputs"] = len(set(d["generated_texts"]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    print(json.dumps(analyse(parser.parse_args().result_dir), ensure_ascii=False, indent=2))
