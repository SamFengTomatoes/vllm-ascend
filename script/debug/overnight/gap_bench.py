"""Bounded BS8 diagnostic, 16 real 8192-token inputs, 1024 generated. Not acceptance."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accept_8k as inputs
from accept_8k import SEED, sha, validate

MODEL = inputs.MODEL = Path(os.getenv("MODEL_DIR", str(inputs.MODEL)))

base = f"http://127.0.0.1:{int(os.environ['PORT'])}"
data = Path(os.getenv("PREPARED", "/prepared"))
leg = os.environ["AFFINITY_LEG"]
if leg not in ("A1", "B1", "B2", "A2"):
    raise ValueError("unknown leg")
dest = Path(os.environ["AFFINITY_RESULTS"]) / leg
profile = os.getenv("AFFINITY_PROFILE", "0") == "1"


def idle_reset():
    before = metrics()
    if before["num_requests_running"] or before["num_requests_waiting"]:
        raise RuntimeError("dedicated idle service required")
    r = requests.post(base + "/reset_prefix_cache", timeout=30)
    r.raise_for_status()
    if r.json().get("success") is not True:
        raise RuntimeError("prefix cache reset failed")


def metrics():
    r = requests.get(base + "/metrics", timeout=10)
    r.raise_for_status()
    values = {}
    for line in r.text.splitlines():
        if not line.startswith("vllm:") or "}" not in line:
            continue
        k = line[5:].partition("{")[0]
        v = line.rsplit("}", 1)[-1].split()[0]
        if k in (
            "num_requests_running",
            "num_requests_waiting",
            "prompt_tokens_total",
            "generation_tokens_total",
            "prefix_cache_hits_total",
            "num_preemptions_total",
            "spec_decode_num_draft_tokens_total",
            "spec_decode_num_accepted_tokens_total",
        ):
            values[k] = values.get(k, 0) + float(v)
    return values


def main():
    """Reset an idle private instance, warm up and check the short closed-loop workload."""
    if not __debug__:
        raise RuntimeError("requires enabled assertions")
    os.umask(0o077)
    rows = validate(data)[:16]
    for _ in range(150):
        try:
            if requests.get(base + "/health", timeout=3).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(4)
    else:
        raise RuntimeError("service not ready")
    dest.mkdir(parents=True)
    idle_reset()
    req = dest / "requests.jsonl"
    req.write_text("".join(json.dumps(dict(row, output_tokens=1024), ensure_ascii=False) + "\n" for row in rows))
    print("input", sha(req.read_bytes()), [r["sample"] for r in rows], flush=True)
    warm = json.loads((data / "warmup.json").read_text())
    r = requests.post(
        base + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": warm["prompt"],
            "add_special_tokens": False,
            "max_tokens": 8,
            "ignore_eos": True,
            "temperature": 0,
        },
        timeout=200,
    )
    r.raise_for_status()
    usage = r.json()["usage"]
    assert usage["prompt_tokens"] == 8192 and usage["completion_tokens"] == 8
    idle_reset()
    before = metrics()
    assert before["num_requests_running"] == before["num_requests_waiting"] == 0
    cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--endpoint",
        "/v1/completions",
        "--base-url",
        base,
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
        str(req),
        "--disable-shuffle",
        "--no-oversample",
        "--skip-chat-template",
        "--custom-output-len",
        "1024",
        "--extra-body",
        '{"add_special_tokens":false}',
        "--temperature",
        "0",
        "--ignore-eos",
        "--request-rate",
        "inf",
        "--max-concurrency",
        "8",
        "--num-prompts",
        "16",
        "--num-warmups",
        "0",
        "--ready-check-timeout-sec",
        "0",
        "--seed",
        str(SEED),
        "--request-id-prefix",
        "gap-",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--metric-percentiles",
        "95,99",
        "--save-detailed",
        "--save-result",
        "--result-dir",
        str(dest),
        "--result-filename",
        "diagnostic.json",
    ]
    (dest / "command.json").write_text(json.dumps(cmd))
    captured = False
    with (
        (dest / "client.log").open("x") as out,
        (dest / "metrics.jsonl").open("x") as counts,
    ):
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if time.monotonic() - start > 520:
                    raise TimeoutError()
                snap = metrics()
                delta = {k: v - before.get(k, 0) for k, v in snap.items()}
                print(json.dumps([time.time_ns(), delta]), file=counts, flush=True)
                if (
                    profile
                    and not captured
                    and delta["num_requests_running"] == 8
                    and delta["prompt_tokens_total"] == 65536
                    and delta["generation_tokens_total"] >= 1800
                ):
                    print("full batch", delta, flush=True)
                    requests.post(base + "/start_profile", timeout=60).raise_for_status()
                    try:
                        time.sleep(2.5)
                    finally:
                        requests.post(base + "/stop_profile", timeout=90).raise_for_status()
                    captured = True
                    print("captured", time.time_ns(), flush=True)
                time.sleep(0.35)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    assert proc.returncode == 0
    result = json.loads((dest / "diagnostic.json").read_text())
    delta = {k: v - before.get(k, 0) for k, v in metrics().items()}
    print(
        "done",
        delta,
        {k: result.get(k) for k in ["completed", "mean_ttft_ms", "mean_tpot_ms"]},
        flush=True,
    )
    assert (
        result["completed"] == 16
        and delta["prompt_tokens_total"] == 131072
        and delta["generation_tokens_total"] == 16384
    )
    summary = {
        "leg": leg,
        "dataset_sha256": sha(req.read_bytes()),
        "profile": captured,
        "metrics": delta,
        "result": {
            k: result.get(k) for k in ("completed", "mean_ttft_ms", "p95_ttft_ms", "mean_tpot_ms", "p95_tpot_ms")
        },
        "output_sha256": [sha(t.encode()) for t in result["generated_texts"]],
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    if captured != profile or delta["prefix_cache_hits_total"] or delta["num_preemptions_total"]:
        raise RuntimeError("profile, cache or preemption check failed")
    if (
        result["input_lens"] != [8192] * 16
        or result["output_lens"] != [1024] * 16
        or len(summary["output_sha256"]) != 16
    ):
        raise RuntimeError("invalid lengths or missing outputs")


if __name__ == "__main__":
    main()
