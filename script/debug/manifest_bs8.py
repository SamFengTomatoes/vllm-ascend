"""Regenerate the fixed-seed vLLM random requests for an independent checksum."""

import asyncio
import hashlib
import json
import sys
from pathlib import Path

from vllm.benchmarks.datasets.datasets import RandomDataset
from vllm.benchmarks.serve import _align_prompts_to_server_tokenizer
from vllm.tokenizers import get_tokenizer

model = "/project/weights/openPangu-2.0-Flash-W4A8-ssz"
tok = get_tokenizer(model, tokenizer_mode="auto", trust_remote_code=True)
requests = RandomDataset(random_seed=20261224).sample(
    tokenizer=tok,
    num_requests=64,
    input_len=8192,
    output_len=8192,
    range_ratio=0.0,
    prefix_len=0,
)
aligned = asyncio.run(_align_prompts_to_server_tokenizer("http://127.0.0.1:18082", model, requests))
rows = []
for i, (raw, req) in enumerate(zip(requests, aligned, strict=True)):
    ids = tok.encode(req.prompt, add_special_tokens=False)
    rows.append(
        {
            "index": i,
            "raw": hashlib.sha256(raw.prompt.encode()).hexdigest(),
            "prompt": hashlib.sha256(req.prompt.encode()).hexdigest(),
            "prefix128": hashlib.sha256(json.dumps(ids[:128]).encode()).hexdigest(),
            "tokens": len(ids),
            "requested_output": req.expected_output_len,
        }
    )
path = Path(sys.argv[1])
path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
print("SHA256", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
print(
    "count, unique, unique prefixes, lengths",
    len(rows),
    len({r["prompt"] for r in rows}),
    len({r["prefix128"] for r in rows}),
    sorted({r["tokens"] for r in rows}),
)
assert len(rows) == len({r["prompt"] for r in rows}) == 64
assert all(r["requested_output"] == 8192 for r in rows)
