"""Exercise page, SWA, DSA and total-length boundaries through the API."""

import argparse
import hashlib
import json
import random

import requests
from probe_api import CFG, TOK, URL


def ids(text):
    return TOK.encode(text, add_special_tokens=False).ids


def build(n):
    rng = random.Random(20261224)
    head = [CFG["bos_token_id"]] + ids("请根据档案回答最后的问题，只输出编号。档案里有多个地点与各自编号。\n")
    key = ids("\n目标地点是昆明，昆明的编号是 72153。\n")
    question = ids("\n根据档案，昆明的编号是多少？只写数字。\n昆明的编号是 ")
    pos = n // 3
    filler = []
    while len(filler) < n:
        number = rng.randrange(10000, 70000)
        filler.extend(ids(f"记录{len(filler)}的编号为 {number}。\n"))
    mid = n - len(question) - len(key) - pos
    tokens = head + filler[: pos - len(head)] + key + filler[pos : pos + mid] + question
    assert len(tokens) == n
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total", type=int, required=True)
    args = parser.parse_args()
    assert 512 <= args.total <= 131072
    out_len = 8
    tokens = build(args.total - out_len)
    print(
        "input",
        len(tokens),
        "sha256",
        hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        flush=True,
    )
    r = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": tokens,
            "temperature": 0,
            "max_tokens": out_len,
            "ignore_eos": True,
            "add_special_tokens": False,
        },
        timeout=(10, 43200),
    )
    print(r.status_code, r.text[:900], flush=True)
    r.raise_for_status()
    data = r.json()
    assert data["usage"]["prompt_tokens"] == len(tokens)
    assert data["usage"]["completion_tokens"] == out_len
    assert data["usage"]["total_tokens"] == args.total
    print("length OK", args.total, flush=True)
    assert "72153" in data["choices"][0]["text"].replace(" ", "")
    print("retrieval OK", flush=True)


if __name__ == "__main__":
    main()
