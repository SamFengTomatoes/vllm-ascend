# SPDX-License-Identifier: Apache-2.0
"""Small deterministic correctness probe. Run once cold, then once with align."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen


def cases(seed):
    rng = random.Random(seed)
    prompt = [rng.randrange(1000, 20000) for _ in range(2304)]
    # A and B diverge immediately after the shared 2048-token boundary.
    a = prompt[:2048] + [8255] * 5
    b = prompt[:2048] + [21072] * 5
    return [
        [("short", prompt[:127])],
        [("edge", prompt[:128])],
        [("over", prompt[:129])],
        [("seed", a)],
        [("fork_a", a), ("fork_b", b)],
        [("again", a)],
        [("cross", prompt[:2174])],
    ]


def request_one(url, rank, name, prompt):
    body = dict(
        model="openpangu-flash",
        prompt=prompt,
        add_special_tokens=False,
        max_tokens=8,
        temperature=0,
        ignore_eos=True,
        return_token_ids=True,
    )
    headers = {"Content-Type": "application/json", "X-data-parallel-rank": str(rank)}
    req = Request(url + "/v1/completions", json.dumps(body).encode(), headers)
    with urlopen(req, timeout=300) as response:
        return dict(case=name, rank=rank, request=body, response=json.load(response))


def check(row, cold, align):
    response = row["response"]
    usage = response["usage"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    tokens = response["choices"][0]["token_ids"]
    size = len(row["request"]["prompt"])
    name = row["case"]
    print(name, "input", size, "cached", cached, "output", tokens, flush=True)
    assert usage["prompt_tokens"] == size and usage["completion_tokens"] == len(tokens) == 8
    assert response["choices"][0]["finish_reason"] == "length"
    if align:
        assert isinstance(cached, int) and 0 <= cached < size and cached % 128 == 0
        if name in ("short", "edge"):
            assert cached == 0
        if name in ("fork_a", "fork_b", "again", "cross"):
            assert cached == 2048, (name, cached)
        assert row["rank"] == cold["rank"] and row["request"] == cold["request"]
        expected = cold["response"]["choices"][0]["token_ids"]
        assert tokens == expected, (name, tokens, expected)
    else:
        assert cached in (None, 0)
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Enable align assertions against a cold JSONL")
    parser.add_argument("--rank", type=int, choices=[0, 1], default=0)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    baseline = {}
    groups = cases(args.seed)
    if args.baseline:
        rows = [json.loads(line) for line in args.baseline.read_text().splitlines()]
        baseline = {row["case"]: row for row in rows}
        names = {name for group in groups for name, _ in group}
        if set(baseline) != names or len(rows) != len(names):
            raise ValueError("Incomplete or duplicate baseline")
        for row in rows:
            check(row, None, False)
    outputs = {}
    errors = []
    url = f"http://127.0.0.1:{args.port}"
    with args.out.open("x", encoding="utf-8") as log, ThreadPoolExecutor(2) as pool:
        for group in groups:
            pending = [pool.submit(request_one, url, args.rank, name, prompt) for name, prompt in group]
            for future in as_completed(pending):
                row = future.result()
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                name = row["case"]
                try:
                    outputs[name] = check(row, baseline.get(name), bool(args.baseline))
                except AssertionError as exc:
                    errors.append((name, str(exc)))
    if errors:
        raise AssertionError(errors)
    assert outputs["seed"] == outputs["fork_a"] == outputs["again"], "A/B fork changed A"
    print("Prefix functional checks passed", flush=True)


if __name__ == "__main__":
    main()
