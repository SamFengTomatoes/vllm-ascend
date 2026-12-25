# SPDX-License-Identifier: Apache-2.0
"""Isolate cache histories with per-case salts on one running all-mode service."""

import argparse
import json
import random
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18082)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    rng = random.Random(20261224)
    tokens = [rng.randrange(1000, 20000) for _ in range(4096)]
    run = uuid4().hex
    bad = []
    with args.out.open("x", encoding="utf-8") as log:

        def request(name, prompt, salt, expected):
            body = dict(
                model="openpangu-flash",
                prompt=prompt,
                add_special_tokens=False,
                temperature=0,
                ignore_eos=True,
                max_tokens=8,
                cache_salt=salt,
                return_token_ids=True,
                logprobs=5,
            )
            req = Request(
                f"http://127.0.0.1:{args.port}/v1/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json", "X-data-parallel-rank": str(args.rank)},
            )
            with urlopen(req, timeout=300) as response:
                data = json.load(response)
            print(json.dumps(dict(case=name, request=body, response=data), ensure_ascii=False), file=log, flush=True)
            ids = data["choices"][0]["token_ids"]
            used = data["usage"]
            hits = (used.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            print(name, len(prompt), hits, ids, flush=True)
            if hits != expected or len(ids) != 8 or used["prompt_tokens"] != len(prompt):
                bad.append((name, "usage", hits, expected))
            return ids

        for length in (128, 256, 2048, 3968):
            salt = f"{run}-{length}"
            target = tokens[: length + 1]
            cold = request(f"{length}-cold", target, salt + "-a", 0)
            request(f"{length}-boundary-seed", tokens[:length], salt + "-b", 0)
            boundary = request(f"{length}-boundary", target, salt + "-b", length)
            # Force a fork immediately after the requested checkpoint.
            seed = tokens[:length] + [999] + tokens[length + 1 :]
            request(f"{length}-internal-seed", seed, salt + "-c", 0)
            internal = request(f"{length}-internal", target, salt + "-c", length)
            if boundary != internal:
                bad.append((length, "boundary/internal mismatch"))
            if cold != internal:
                bad.append((length, "cold/internal mismatch"))
    if bad:
        raise AssertionError(bad)
    print("PASS all cold, boundary and internal requests")


if __name__ == "__main__":
    main()
