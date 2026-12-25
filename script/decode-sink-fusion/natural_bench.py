# -*- coding: utf-8 -*-
"""Natural-language greedy completions against the local OpenPangu service.

usage: python3 natural_bench.py <tag>   -> writes /project/logs/ab-natural-<tag>.json
"""
import concurrent.futures
import json
import sys
import urllib.request

URL = "http://127.0.0.1:18082/v1/completions"
PROMPTS = [
    "The capital of France is",
    "Question: What is 17 times 23?\nAnswer:",
    "The first three prime numbers are",
    "Water boils at a temperature of",
    "The largest planet in the solar system is",
    "Question: If a train travels 60 kilometers in 45 minutes, what is its average speed in km/h?\nAnswer:",
    "The chemical symbol for gold is",
    "In English, the plural of the word 'child' is",
    "Question: What is the remainder when 100 is divided by 7?\nAnswer:",
    "The author of the play 'Romeo and Juliet' is",
    "A triangle has angles of 50 and 60 degrees. The third angle is",
    "The country where the city of Kyoto is located is",
    "Question: Simplify the expression 2(x + 3) - 4.\nAnswer:",
    "The opposite of the word 'ancient' is",
    "The number of days in a leap year is",
    "Question: Which is larger, 3/7 or 4/9?\nAnswer:",
]


def call(prompt):
    body = {
        "model": "openpangu-flash",
        "prompt": prompt,
        "max_tokens": 64,
        "min_tokens": 64,
        "temperature": 0,
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        text = json.load(response)["choices"][0]["text"]
    return prompt, text


with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    results = list(pool.map(call, PROMPTS))

out = f"/project/logs/ab-natural-{sys.argv[1]}.json"
with open(out, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=1)
print("saved", out, "prompts", len(results))
for prompt, text in results[:4]:
    print(repr(prompt), "->", repr(text[:80]))
