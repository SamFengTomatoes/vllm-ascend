# SPDX-License-Identifier: Apache-2.0
"""Offline validation of the acceptance checks. No model or accelerator."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "script/debug"))
import accept_8k as bench  # noqa: E402


def sample(n=16, ttft=1.5, tpot=14):
    duration = ttft + 8191 * tpot / 1000
    times = [(i // 8) * (duration + 0.1) + (i % 8) * 0.001 for i in range(n)]
    outputs = [str(i) for i in range(n)]
    d = dict(
        num_prompts=n,
        completed=n,
        failed=0,
        max_concurrency=8,
        request_rate="inf",
        input_lens=[8192] * n,
        output_lens=[8192] * n,
        generated_texts=outputs,
        start_times=times,
        latencies=[duration] * n,
        ttfts=[ttft] * n,
        output_throughput=1,
    )
    for p in ("mean", "p95", "p99"):
        d[f"{p}_ttft_ms"] = ttft * 1000
        d[f"{p}_tpot_ms"] = tpot
    rows = [
        dict(
            index=i,
            start=times[i],
            latency=duration,
            ttft=ttft,
            input=8192,
            output=8192,
            success=True,
            error="",
            text=t,
            sample=i,
        )
        for i, t in enumerate(outputs)
    ]
    return d, rows


@pytest.mark.parametrize("n", [16, 64])
def test_exact_threshold(n):
    report = bench.summarize(*sample(n), n)
    assert report["thresholds_met"] and len(report["refill_ms"]) == n - 8


@pytest.mark.parametrize(
    "field",
    ["input_lens", "output_lens", "start_times", "failed", "generated_texts", "max_concurrency", "request_rate"],
)
def test_reject_damaged_run(field):
    d, rows = sample()
    if isinstance(d[field], list):
        d[field][0] = 256
    else:
        d[field] = 1
    with pytest.raises(ValueError):
        bench.summarize(d, rows, 16)


def test_short_or_missing_response():
    d, rows = sample()
    with pytest.raises(ValueError):
        bench.summarize(d, rows[:-1], 16)
    rows[0]["output"] = 256
    with pytest.raises(ValueError):
        bench.summarize(d, rows, 16)


def test_limits_and_repetition():
    assert not bench.summarize(*sample(tpot=14.1), 16)["thresholds_met"]
    assert not bench.summarize(*sample(ttft=1.501), 16)["thresholds_met"]
    assert bench.repeated_tail("故事" * 600)
    assert not bench.repeated_tail("正文")
