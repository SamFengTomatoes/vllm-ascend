"""Summarize the four measured host windows without pooling ranks."""

import argparse
import json
from pathlib import Path

from affinity_host import HOSTS, analyze, summarize


def compare(out, marks, results):
    legs = {}
    reports = {}
    reference = None
    for leg in ("A1", "B1", "B2", "A2"):
        for edge in ("before", "after"):
            evidence = json.loads((out / f"{leg}.{edge}.json").read_text())
            if not evidence["ok"] or evidence["expect"] != ("bound" if leg.startswith("B") else "original"):
                raise ValueError(f"{leg} affinity verification failed")
        left, right = (int((out / f"{leg}.{side}").read_text()) for side in ("left", "right"))
        summary = json.loads((results / leg / "summary.json").read_text())
        if reference is None:
            reference = summary
        if (
            summary["leg"] != leg
            or summary["dataset_sha256"] != reference["dataset_sha256"]
            or summary["profile"] != reference["profile"]
        ):
            raise ValueError("inconsistent experiment")
        stats = summary["metrics"]
        total = stats["spec_decode_num_draft_tokens_total"]
        rate = stats["spec_decode_num_accepted_tokens_total"] / total
        report = analyze(marks, left, right)
        if report["warnings"] or not report["steady_steps"]:
            raise ValueError(f"{leg} invalid host coverage: {report['warnings']}")
        reports[leg] = report
        changes = sum(a != b for a, b in zip(reference["output_sha256"], summary["output_sha256"], strict=True))
        legs[leg] = {
            "vs_A1_changed": changes,
            "acceptance": rate,
            "steps": report["steady_steps"],
            "benchmark": summary["result"],
            "hosts": report["hosts"],
        }
    delta = {}
    for role in HOSTS:
        a, b = (summarize(reports[p + "1"]["raw_ns"][role] + reports[p + "2"]["raw_ns"][role]) for p in "AB")
        delta[role] = {
            k: {"median": round(a[k][2] - b[k][2], 5), "p95": round(a[k][3] - b[k][3], 5)}
            for k in sorted(a.keys() & b.keys())
        }
    return {
        "legs": legs,
        "pooled_A_minus_B_ms": delta,
        "profile": reference["profile"],
        "units": "n, mean, median, p95, max (ms). Host intervals overlap. Check output drift and acceptance.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "marks", "results"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.out, args.marks, args.results), indent=2, allow_nan=False))
