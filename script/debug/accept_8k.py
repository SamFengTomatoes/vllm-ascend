# SPDX-License-Identifier: Apache-2.0
"""Prepare, record and verify OpenPangu long-form continuation benchmarks."""

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

LENGTH = 8192
BS = 8
SEED = 20261225
BOOKS = {
    "24264": ("紅樓夢", "ff1526996bf4b81807651921a85e5c1c0f1d1d123c9fa4553057ba6a3ec72011"),
    "23962": ("西遊記", "bd18088ccb70d3164e3a4bc9805a6ea72095d6cc3891e4f172ed0a3d281292bb"),
}
MODEL = Path("/project/weights/openPangu-2.0-Flash-W4A8-ssz")
TOKENIZER_SHA = "7816b7b6138024e37c508ff82321e11b5ee559289184fa18f7536a3e460d3941"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def make_prompt(tok, text, start, stop):
    # Use full Unicode character boundaries and re-tokenize the final chat
    # string. Byte-level BPE slices can end inside a Chinese character.
    excerpt = text[start:stop]
    user = "请续写下面的小说，沿用原文的叙事视角、语言和人物关系。从结尾续写长篇，避免重复。\n\n"

    def render(fragment):
        return tok.apply_chat_template(
            [{"role": "user", "content": user + fragment}], tokenize=False, add_generation_prompt=True
        )

    prefix = len(tok.encode(render(""), add_special_tokens=False))
    encoded = tok(excerpt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    require(len(offsets) > LENGTH, "source interval too short")
    for shift in range(8):
        begin = offsets[shift][0]
        for step in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            end = offsets[LENGTH - prefix - 1 + shift + step][1]
            prompt = render(excerpt[begin:end])
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) == LENGTH:
                return prompt, ids, (start + begin, start + end)
    raise ValueError(f"No exact token boundary at {start}")


def prepare(raw, dest):
    from vllm.tokenizers import get_tokenizer

    digest = sha((MODEL / "tokenizer.json").read_bytes())
    require(digest == TOKENIZER_SHA, "wrong tokenizer")
    tok = get_tokenizer(str(MODEL), trust_remote_code=True)
    rng = random.Random(SEED)
    rows, manifest, prefixes = [], [], set()
    for book, (title, expected) in BOOKS.items():
        data = (raw / f"pg{book}.full").read_bytes()
        require(sha(data) == expected, f"pg{book} source changed")
        text = data.decode("utf-8-sig").replace("\r\n", "\n")
        text = text[text.index("第一回") : text.index("*** END OF THE PROJECT GUTENBERG")]
        # Disjoint intervals. Reserve an extra independent prompt for warmup.
        indices = list(range(33))
        rng.shuffle(indices)
        for index in indices:
            lo, hi = len(text) * index // 33, len(text) * (index + 1) // 33
            start = text.index("\n", lo, hi) + 1
            prompt, ids, span = make_prompt(tok, text, start, hi)
            require(tuple(ids[:128]) not in prefixes, "duplicate first KV page")
            prefixes.add(tuple(ids[:128]))
            sample = f"pg{book}-{index:02d}"
            rows.append({"prompt": prompt, "output_tokens": LENGTH, "sample": sample})
            manifest.append(
                dict(
                    sample=sample,
                    title=title,
                    source=f"https://www.gutenberg.org/ebooks/{book}",
                    raw_sha256=expected,
                    char_span=span,
                    input_tokens=len(ids),
                    text_sha256=sha(prompt.encode()),
                    token_sha256=sha(json.dumps(ids).encode()),
                )
            )
    # Alternate books so the fixed development subset is balanced.
    order = [j for i in range(32) for j in (i, i + 33)]
    dest.mkdir(parents=True, exist_ok=False)
    with (dest / "requests.jsonl").open("x") as f:
        for j in order:
            print(json.dumps(rows[j], ensure_ascii=False), file=f)
    save(dest / "warmup.json", rows[32])
    save(
        dest / "manifest.json",
        dict(
            seed=SEED,
            tokenizer_sha256=digest,
            dataset_sha256=sha((dest / "requests.jsonl").read_bytes()),
            warmup=manifest[32],
            rows=[manifest[j] for j in order],
        ),
    )
    print("Prepared 64 different 8192-token inputs and an independent warmup", dest, flush=True)


def validate(data):
    meta = json.loads((data / "manifest.json").read_text())
    rows = lines(data / "requests.jsonl")
    require(meta["tokenizer_sha256"] == TOKENIZER_SHA == sha((MODEL / "tokenizer.json").read_bytes()), "tokenizer")
    require(meta["dataset_sha256"] == sha((data / "requests.jsonl").read_bytes()), "dataset checksum")
    require(len(rows) == len(meta["rows"]) == 64 and len({r["prompt"] for r in rows}) == 64, "dataset size")
    for row, ref in zip(rows, meta["rows"], strict=True):
        require(
            row["output_tokens"] == ref["input_tokens"] == LENGTH
            and sha(row["prompt"].encode()) == ref["text_sha256"]
            and row["sample"] == ref["sample"],
            "bad prompt",
        )
    return rows


def benchmark(data, dest, n, port):
    from vllm.benchmarks.lib.endpoint_request_func import ASYNC_REQUEST_FUNCS
    from vllm.entrypoints.cli.main import main as cli

    rows = validate(data)
    command = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--endpoint",
        "/v1/completions",
        "--base-url",
        f"http://127.0.0.1:{port}",
        "--model",
        str(MODEL),
        "--served-model-name",
        "openpangu-flash",
        "--tokenizer",
        str(MODEL),
        "--trust-remote-code",
        "--dataset-name",
        "custom",
        "--dataset-path",
        str(data / "requests.jsonl"),
        "--disable-shuffle",
        "--no-oversample",
        "--skip-chat-template",
        "--custom-output-len",
        str(LENGTH),
        "--extra-body",
        '{"add_special_tokens":false}',
        "--temperature",
        "0",
        "--ignore-eos",
        "--request-rate",
        "inf",
        "--max-concurrency",
        str(BS),
        "--num-prompts",
        str(n),
        "--num-warmups",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--seed",
        str(SEED),
        "--request-id-prefix",
        "novel-",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "95,99",
        "--save-detailed",
        "--save-result",
        "--result-dir",
        str(dest),
        "--result-filename",
        "pilot.json",
    ]
    save(dest / "command.json", command)
    save(dest / "manifest.json", json.loads((data / "manifest.json").read_text()))
    original = ASYNC_REQUEST_FUNCS["openai"]
    # The upstream CLI only writes generated_texts at the end of the run.
    # Preserve each finished response without changing scheduling or timings.
    with (dest / "responses.jsonl").open("x") as log:

        async def record(request_func_input, session, pbar=None):
            req = request_func_input
            i = int(req.request_id.removeprefix("novel-"))
            require(0 <= i < n and req.prompt == rows[i]["prompt"] and req.output_len == LENGTH, "request changed")
            result = await original(request_func_input=req, session=session, pbar=pbar)
            item = dict(
                index=i,
                sample=rows[i]["sample"],
                start=result.start_time,
                latency=result.latency,
                ttft=result.ttft,
                input=result.prompt_len,
                output=result.output_tokens,
                success=result.success,
                text=result.generated_text,
                error=result.error,
            )
            print(json.dumps(item, ensure_ascii=False), file=log, flush=True)
            return result

        ASYNC_REQUEST_FUNCS["openai"] = record
        sys.argv = command
        try:
            cli()
        finally:
            ASYNC_REQUEST_FUNCS["openai"] = original


def metrics(text):
    counts = Counter()
    for line in text.splitlines():
        match = re.match(r"^vllm:(\w+)(?:\{.*\})? (\S+)", line)
        if match:
            counts[match[1]] += float(match[2])
    return counts


def repeated_tail(text):
    return (
        any(text[-k:] * (1024 // k) == text[-(1024 // k * k) :] for k in range(1, 257)) if len(text) >= 1024 else False
    )


def summarize(d, responses, n):
    require(n in (16, 64) and d["num_prompts"] == n == d["completed"] and d["failed"] == 0, "request failures")
    require(d["max_concurrency"] == BS and str(d["request_rate"]).lower() == "inf", "wrong backpressure")
    require(d["input_lens"] == d["output_lens"] == [LENGTH] * n, "non-8192 length")
    require(sorted(r["index"] for r in responses) == list(range(n)), "incomplete response log")
    for r in responses:
        require(r["input"] == r["output"] == LENGTH and r["success"] and not r["error"], "invalid usage")
        require(r["text"] and r["text"] == d["generated_texts"][r["index"]], "missing output")
    starts = d["start_times"]
    require(len(starts) == len(d["ttfts"]) == len(d["latencies"]) == n, "missing timings")
    for r in responses:
        i = r["index"]
        require(
            r["start"] == starts[i] and r["latency"] == d["latencies"][i] and r["ttft"] == d["ttfts"][i],
            "response timing differs from CLI",
        )
    ends = [t + duration for t, duration in zip(starts, d["latencies"], strict=True)]
    events = sorted([(t, 1) for t in starts] + [(t, -1) for t in ends])
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(peak, active)
    require(peak == BS, f"peak concurrency {peak}")
    ordered = sorted(starts)
    gaps = [(a - b) * 1000 for a, b in zip(ordered[BS:], sorted(ends)[:-BS], strict=True)]
    require(min(gaps) >= -0.001, "inflight > 8")
    times = {
        key: d[key]
        for key in (
            "mean_ttft_ms",
            "p95_ttft_ms",
            "p99_ttft_ms",
            "mean_tpot_ms",
            "p95_tpot_ms",
            "p99_tpot_ms",
            "output_throughput",
        )
    }
    require(all(math.isfinite(x) and x > 0 for x in times.values()), "invalid timings")
    tpots = [(duration - t) * 1000 / (LENGTH - 1) for duration, t in zip(d["latencies"], d["ttfts"], strict=True)]
    require(
        abs(statistics.mean(tpots) - times["mean_tpot_ms"]) < 1e-4
        and abs(statistics.mean(d["ttfts"]) * 1000 - times["mean_ttft_ms"]) < 1e-4,
        "metric mismatch",
    )
    repeated = [r["sample"] for r in responses if repeated_tail(r["text"])]
    passed = times["mean_ttft_ms"] <= 1500 and times["mean_tpot_ms"] <= 14
    return dict(
        **times,
        requests=n,
        peak=peak,
        refill_ms=gaps,
        fill_s=ordered[BS - 1] - ordered[0],
        last_dispatch_s=ordered[-1] - ordered[0],
        drain_s=max(ends) - ordered[-1],
        repeated_tail_samples=repeated,
        acceptance_rate=d.get("spec_decode_acceptance_rate"),
        thresholds_met=passed,
        stage="development" if n == 16 else "formal",
    )


def classify(result):
    """Forced-length performance is separate from natural stopping quality."""
    result["quality_note"] = "TAIL_LOOP" if result["repeated_tail_samples"] else "NOT_EVALUATED"
    if not result["counters_match"]:
        result["verdict"] = "INVALID"
    elif not result["thresholds_met"]:
        result["verdict"] = "FAIL"
    elif result["stage"] == "formal" and result["repeated_tail_samples"]:
        result["verdict"] = "REVIEW"
    else:
        result["verdict"] = "PASS"


def audit(dest, n):
    d = json.loads((dest / "pilot.json").read_text())
    result = summarize(d, lines(dest / "responses.jsonl"), n)
    delta = metrics((dest / "after").read_text())
    delta.subtract(metrics((dest / "before").read_text()))
    queries = delta["prefix_cache_queries_total"]
    result.update(
        cache_hits=delta["prefix_cache_hits_total"],
        cache_queries=queries,
        hit_rate=delta["prefix_cache_hits_total"] / queries if queries else None,
        preemptions=delta["num_preemptions_total"],
    )
    result["server_tokens"] = [delta[k] for k in ("prompt_tokens_total", "generation_tokens_total")]
    window = (dest / "window").read_text()
    samples = [metrics(x) for x in re.split(r"(?m)^\d+\.\d+$", window) if "num_requests_running" in x]
    result["server_peak_running"] = max((s["num_requests_running"] for s in samples), default=0)
    result["server_peak_waiting"] = max((s["num_requests_waiting"] for s in samples), default=0)
    result["monitor_gaps"] = window.count("missing")
    valid = bool(samples) and result["server_peak_running"] > 0 and result["server_tokens"] == [n * LENGTH] * 2
    result["counters_match"] = valid
    classify(result)
    save(dest / "summary.json", result)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "bench", "audit", "validate"])
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--count", type=int, choices=[16, 64], default=16)
    parser.add_argument("--port", type=int, default=18082)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data, args.dest)
    elif args.action == "validate":
        validate(args.data)
    elif args.action == "bench":
        benchmark(args.data, args.dest, args.count, args.port)
    else:
        sys.exit(audit(args.dest, args.count))
