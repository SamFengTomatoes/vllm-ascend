"""Eight short questions, no forced length. Save each response on completion."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

API = "http://127.0.0.1:18082"
PROMPTS = [
    "讲给小学生听，为什么有时白天也能看见月亮？用两句话回答。",
    "仓库有36箱苹果，每箱12个，送走了75个。还剩多少个？写出算式和结果。",
    "将这句话译成英文：如果明天不下雨，我们就去公园散步。只给译文。",
    "按时间顺序列出秦朝、宋朝、汉朝、唐朝，并给出它们各自的开国皇帝。",
    "用 Python 写一个判断字符串是否为回文的函数，并给一个调用示例。",
    "请写一封60字以内的通知，告诉同学们周五的读书会改在图书馆二楼举行。",
    "小青比小华高，小华比小林高。谁最矮？请说明推断过程。",
    "用三个要点解释缓存命中率低可能有哪些原因。每个要点只写一句话。",
]


def snapshot():
    r = requests.get(API + "/metrics", timeout=10)
    r.raise_for_status()

    def count(k):
        return sum(int(float(row.split()[-1])) for row in r.text.splitlines() if row.startswith("vllm:" + k + "{"))

    assert count("num_requests_running") == count("num_requests_waiting") == 0
    return [count("spec_decode_num_" + k + "_tokens_total") for k in ("accepted", "draft")]


def call(i):
    r = requests.post(
        API + "/v1/chat/completions",
        json={
            "model": "openpangu-flash",
            "messages": [{"role": "user", "content": PROMPTS[i]}],
            "temperature": 0,
            "chat_template_kwargs": {"thinking": False},
            "max_tokens": 128,
            "return_token_ids": True,
        },
        timeout=180,
    )
    r.raise_for_status()
    data = r.json()
    c = data["choices"][0]
    text = c["message"]["content"]
    return {
        "i": i,
        "prompt": PROMPTS[i],
        "text": text,
        "tokens": c.get("token_ids"),
        "finish": c["finish_reason"],
        "usage": data["usage"],
    }


def main():
    before = snapshot()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(call, i) for i in range(8)]):
            print(json.dumps(future.result(), ensure_ascii=False), flush=True)
    after = snapshot()
    a, d = [x - y for x, y in zip(after, before, strict=True)]
    print(
        json.dumps({"accepted": a, "drafted": d, "rate": a / d if d else None}),
        flush=True,
    )


if __name__ == "__main__":
    main()
