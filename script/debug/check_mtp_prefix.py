"""Compare MTP continuations to independent one-token prefill calls."""

import requests
from probe_api import CASES, URL, encode


def generate(prompt, count):
    response = requests.post(
        URL + "/v1/completions",
        json={
            "model": "openpangu-flash",
            "prompt": prompt,
            "max_tokens": count,
            "add_special_tokens": False,
            "temperature": 0,
            "return_token_ids": True,
            "ignore_eos": True,
            "logprobs": 5,
        },
        timeout=(10, 600),
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    assert len(choice["token_ids"]) == count
    return choice


def main():
    mismatch = 0
    compared = 0
    for text, _ in CASES:
        prompt = encode(text)
        step = generate(prompt, 8)
        tokens = step["token_ids"]
        print(text, tokens)
        for i, actual in enumerate(tokens):
            ref = generate(prompt + tokens[:i], 1)
            expected = ref["token_ids"][0]
            top = ref["logprobs"]["top_logprobs"][0]
            print(
                i,
                actual,
                expected,
                "prefill",
                top,
                "step",
                step["logprobs"]["top_logprobs"][i],
                flush=True,
            )
            compared += 1
            mismatch += actual != expected
    print("mismatch", mismatch, "of", compared)


if __name__ == "__main__":
    main()
