"""Verify official template, stream termination and conversation context."""

import json

import requests
from probe_api import URL

messages = [{"role": "user", "content": "记住我的暗号是蓝鲸。只回答好的。"}]
for step in (1, 2):
    answer = []
    with requests.post(
        URL + "/v1/chat/completions",
        json={
            "model": "openpangu-flash",
            "messages": messages,
            "temperature": 0,
            "chat_template_kwargs": {"thinking": False},
            "max_tokens": 32,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        stream=True,
        timeout=360,
    ) as result:
        if not result.ok:
            print(result.text[:600])
        result.raise_for_status()
        done = False
        usage = None
        for line in result.iter_lines():
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                done = True
                break
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                part = choice["delta"].get("content")
                if part:
                    answer.append(part)
    content = "".join(answer)
    print(step, done, usage, repr(content), flush=True)
    assert done and usage and content
    if step == 1:
        messages.extend(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "我的暗号是什么？只回答暗号。"},
            ]
        )
    else:
        assert "蓝鲸" in content
