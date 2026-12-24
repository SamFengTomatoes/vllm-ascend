"""Report first layer that differs across identical short requests."""

import sys
from pathlib import Path

import requests
from probe_api import CASES, URL, encode
from safetensors.torch import load_file

s = encode(CASES[0][0])
for i in range(4):
    response = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": s,
            "temperature": 0,
            "add_special_tokens": False,
            "return_token_ids": True,
            "max_tokens": 1,
            "logprobs": 4,
        },
        timeout=120,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    print(choice["token_ids"], choice["logprobs"]["top_logprobs"], flush=True)

root = Path("/project/logs")
traces = sorted(root.glob("trace-*-0.safetensors"), key=lambda f: f.stat().st_mtime)
if not traces or "--only-api" in sys.argv:
    sys.exit(0)
path = traces[-1]
first = load_file(path)
for step in range(1, 4):
    other = load_file(str(path).replace("-0.safetensors", f"-{step}.safetensors"))
    diff = 0
    for key in sorted(first):
        delta = (first[key].float() - other[key].float()).abs()
        if not delta.any():
            continue
        diff += 1
        if diff <= 9:
            print(step, key, delta.max().item(), (delta > 0).sum().item(), delta.numel())
    print(step, "different tensors", diff, "/", len(first))
