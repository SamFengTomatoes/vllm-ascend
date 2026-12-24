"""Run inside the isolated project container. Functional checks only."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from tokenizers import Tokenizer

URL = "http://127.0.0.1:18082"
MODEL = Path("/project/weights/openPangu-2.0-Flash-W4A8-ssz")
CFG = json.loads((MODEL / "config.json").read_text())
TOK = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
CASES = [("中国的首都是", 8255), ("1+1=", 17), ("The capital of France is", 21072)]


def encode(text):
    return [CFG["bos_token_id"]] + TOK.encode(text, add_special_tokens=False).ids


def complete(tokens, count=8):
    result = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": tokens,
            "temperature": 0,
            "add_special_tokens": False,
            "return_token_ids": True,
            "max_tokens": count,
        },
        timeout=(10, 1800),
    )
    print(result.status_code, result.text[:1600], flush=True)
    result.raise_for_status()
    data = result.json()
    assert data["usage"]["prompt_tokens"] == len(tokens)
    choice = data["choices"][0]
    assert choice["finish_reason"] in {"length", "stop"}
    assert choice["token_ids"] and len(choice["token_ids"]) > 1
    return choice["token_ids"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cross-page", action="store_true")
    args = parser.parse_args()
    requests.get(URL + "/health", timeout=10).raise_for_status()
    inputs = [encode(text) for text, _ in CASES]
    first = complete(inputs[0])
    with ThreadPoolExecutor(max_workers=2) as executor:
        actual = list(executor.map(complete, inputs[1:] + inputs[:1]))
    ids = [first[0], actual[0][0], actual[1][0]]
    print("first tokens", ids, "repeat", first == actual[-1], flush=True)
    assert ids == [expected for _, expected in CASES]
    assert first == actual[-1]
    if args.cross_page:
        sequence = encode("记住代号为蓝鲸。" + "这是无关内容。" * 55 + "请回答，代号是")
        assert len(sequence) > 256
        continued = complete(sequence)
        assert complete(sequence + continued[:2], 6) == continued[2:]


if __name__ == "__main__":
    main()
