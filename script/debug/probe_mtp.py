"""Check real MTP counters and greedy output at multiple request widths."""

import json
import time

import requests
from probe_api import CASES, URL, encode


def counters():
    result = requests.get(URL + "/metrics", timeout=10)
    result.raise_for_status()
    values = {}
    for line in result.text.splitlines():
        if not line.startswith("vllm:spec_decode_num_"):
            continue
        name = line.split("{")[0]
        if not name.endswith("_total"):
            continue
        if "per_pos" in name:
            print(line)
        else:
            values[name] = values.get(name, 0) + int(float(line.split()[-1]))
    return values


def run(batch):
    prompts = [encode(CASES[i % 3][0]) for i in range(batch)]
    resp = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": prompts,
            "add_special_tokens": False,
            "temperature": 0,
            "return_token_ids": True,
            "ignore_eos": True,
            "max_tokens": 32,
        },
        timeout=(10, 900),
    )
    resp.raise_for_status()
    data = resp.json()
    choices = sorted(data["choices"], key=lambda c: c["index"])
    assert len(choices) == batch
    assert data["usage"]["prompt_tokens"] == sum(map(len, prompts))
    assert data["usage"]["completion_tokens"] == batch * 32
    out = [c["token_ids"] for c in choices]
    print("batch", batch, "tokens", json.dumps(out), flush=True)
    for i, ids in enumerate(out):
        assert len(ids) == 32 and ids[0] == CASES[i % 3][1]
    return out


def main():
    start = counters()
    base = run(1)[0]
    for n in (2, 4, 8, 3, 1):
        out = run(n)
        print("first sequence agrees with single", out[0] == base)
        if n == 1:
            assert out[0] == base
    time.sleep(2)
    end = counters()
    diff = {k: v - start.get(k, 0) for k, v in end.items()}
    print("delta", diff)
    drafts, tokens, accepted = (
        diff[f"vllm:spec_decode_num_{k}_total"] for k in ("drafts", "draft_tokens", "accepted_tokens")
    )
    assert drafts > 0 and 0 < accepted <= tokens <= 3 * drafts
    print("tokens per draft", tokens / drafts)
    print("acceptance", accepted / tokens, "mean accepted length", 1 + accepted / drafts)


if __name__ == "__main__":
    main()
