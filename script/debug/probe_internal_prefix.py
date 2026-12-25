# SPDX-License-Identifier: Apache-2.0
"""Compare hits in the middle of a 4K prefill with cold or boundary-seeded controls."""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from probe_prefix import request_one


def probe(port, path, mode, baseline, rank):
    rng = random.Random(20261225)
    cases = []
    for length in (128, 256, 2048, 3968):
        prefix = [rng.randrange(1000, 20000) for _ in range(length)]
        # A 4K seed prefill spans the checkpoint. The control ends at the boundary.
        seed = prefix + [1003] * (4096 - length if mode == "internal" else 0)
        cases.append((length, seed, [prefix + [t] * 5 for t in (8255, 21072)]))
    gold = {}
    if baseline:
        for line in baseline.read_text().splitlines():
            row = json.loads(line)
            gold[row["case"]] = row
    errors = []
    url = f"http://127.0.0.1:{port}"
    with path.open("x") as log, ThreadPoolExecutor(2) as pool:
        for length, seed, branches in cases:

            def save(row, length=length):
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                response = row["response"]
                usage = response["usage"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                tokens = response["choices"][0]["token_ids"]
                name = row["case"]
                print(name, "cached", cached, tokens, flush=True)
                if len(tokens) != 8 or usage["prompt_tokens"] != len(row["request"]["prompt"]):
                    errors.append((name, "length"))
                if "seed" in name:
                    return
                if cached != (0 if mode == "cold" else length):
                    errors.append((name, "cache", cached))
                if baseline:
                    expected = gold[name]
                    if (
                        expected["request"] != row["request"]
                        or expected["rank"] != rank
                        or expected["response"]["choices"][0]["token_ids"] != tokens
                    ):
                        errors.append((name, "ID mismatch"))

            if mode != "cold":
                save(request_one(url, rank, f"seed-{length}", seed))
            futures = [pool.submit(request_one, url, rank, f"branch-{length}-{i}", p) for i, p in enumerate(branches)]
            for future in futures:
                save(future.result())
    if errors:
        raise AssertionError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--mode", choices=["cold", "boundary", "internal"], required=True)
    args = parser.parse_args()
    probe(args.port, args.out, args.mode, args.baseline, args.rank)
