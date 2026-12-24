"""Collect prefill and BS8 decode independently. Never report this as latency."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from probe_api import MODEL, URL
from vllm.benchmarks.datasets.datasets import RandomDataset
from vllm.tokenizers import get_tokenizer


def stats():
    resp = requests.get(URL + "/metrics", timeout=15)
    resp.raise_for_status()
    result = {}
    for name in ("num_requests_running", "num_requests_waiting", "prompt_tokens_total"):
        result[name] = sum(
            float(row.split()[-1]) for row in resp.text.splitlines() if row.startswith("vllm:" + name + "{")
        )
    return result


def run(prompts, length):
    resp = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": prompts,
            "temperature": 0,
            "max_tokens": length,
            "add_special_tokens": False,
            "ignore_eos": True,
            "return_token_ids": True,
        },
        timeout=(10, 1200),
    )
    resp.raise_for_status()
    data = resp.json()
    print("usage", data["usage"], flush=True)
    assert data["usage"]["prompt_tokens"] == 8192 * len(prompts)
    assert data["usage"]["completion_tokens"] == length * len(prompts)
    assert len(data["choices"]) == len(prompts)
    for item in sorted(data["choices"], key=lambda x: x["index"]):
        digest = hashlib.sha256(json.dumps(item["token_ids"]).encode()).hexdigest()
        print(
            "output",
            item["index"],
            digest,
            json.dumps(item, ensure_ascii=False),
            flush=True,
        )


def control(action):
    requests.post(URL + "/" + action + "_profile", timeout=300).raise_for_status()
    print(action, time.time(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("window", choices=("prefill", "decode", "both", "inputs"))
    parser.add_argument("--manifest", type=Path, default=Path("/project/logs/requests64.jsonl"))
    args = parser.parse_args()
    tok = get_tokenizer(str(MODEL), tokenizer_mode="auto", trust_remote_code=True)
    # Recreate the original input manifest locally. Send only eight plus one warmup.
    rows = RandomDataset(random_seed=20261224).sample(
        tokenizer=tok,
        num_requests=64,
        input_len=8192,
        output_len=8192,
        range_ratio=0.0,
        prefix_len=0,
    )
    manifest = args.manifest.read_text()
    prompts = []
    for row, line in zip(rows[:9], manifest.splitlines()[:9], strict=True):
        assert hashlib.sha256(row.prompt.encode()).hexdigest() == json.loads(line)["prompt"]
        tokens = tok.encode(row.prompt, add_special_tokens=True)
        assert len(tokens) == 8192
        prompts.append(tokens)
    assert len({tuple(p[:128]) for p in prompts}) == 9
    if args.window == "inputs":
        print("profile input checks passed")
        return
    assert stats()["num_requests_running"] == stats()["num_requests_waiting"] == 0
    run(prompts[8:], 8)
    before = stats()["prompt_tokens_total"]
    profile_root = Path("/project/logs/npu-profile")
    old = set(profile_root.glob("*ascend_pt"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        if args.window != "decode":
            control("start")
        try:
            worker = pool.submit(run, prompts[:8], 32 if args.window == "prefill" else 256)
            if args.window != "prefill":
                deadline = time.monotonic() + 360
                while time.monotonic() < deadline:
                    if worker.done():
                        worker.result()
                        raise RuntimeError("No stable BS8 window")
                    sample = stats()
                    if (
                        sample["prompt_tokens_total"] - before == 65536
                        and sample["num_requests_running"] == 8
                        and sample["num_requests_waiting"] == 0
                    ):
                        print("decode begin", sample, flush=True)
                        break
                    time.sleep(0.25)
                else:
                    raise TimeoutError("BS8 prefill did not finish")
                if args.window == "both":
                    control("stop")
                    print(
                        "prefill",
                        sorted(str(p) for p in set(profile_root.glob("*ascend_pt")) - old),
                    )
                control("start")
                time.sleep(1.5)
                end = stats()
                print("decode end", end, flush=True)
                assert end == sample
            worker.result()
        finally:
            control("stop")
    for p in sorted(set(profile_root.glob("*ascend_pt")) - old):
        print("trace", p)


if __name__ == "__main__":
    main()
