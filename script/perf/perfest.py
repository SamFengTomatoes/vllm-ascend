#!/usr/bin/env python3
"""vLLM / SGLang 流式推理性能测试脚本。

核心改动：
  * 新增 --tokenizer-path：每个请求的流式输出文本都会被保存下来，测试结束后统一用词表对
    整段输出重新分词计数，平均增量时延(TPOT) = 总增量耗时 / 总增量 token 数。
    这样 MTP / 投机解码一次返回多个 token 时，时延也不会被算错。
  * 其余修复见文末 main 前的注释与交付的修改表。
"""

import argparse
import csv
import json
import logging
import math
import os
import random
import sys
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from queue import Empty, Queue
from threading import Barrier

import regex as re
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CB_RANDOM_TIME = (2, 5)  # 连续批次：各 worker 启动前的随机错峰时间(秒)
# Inference-Type: stream 与单次调用脚本保持一致，部分网关/代理依赖它按流式方式转发
DEFAULT_HEADERS = {"Content-Type": "application/json", "Inference-Type": "stream"}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler()],
)


def percentile(values, p):
    """线性插值分位数，values 为空返回 nan。"""
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def brief_error(text, limit=200):
    """把代理/网关返回的整页 HTML 压缩成一行可读信息。"""
    text = text or ""
    m = re.search(r"<title>(.*?)</title>", text, re.S | re.I)
    title = m.group(1).strip() if m else ""
    body = re.sub(r"<(script|style).*?</\1>", " ", text, flags=re.S | re.I)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"\s+", " ", body).strip()
    msg = f"[{title}] {body}" if title else body
    return msg[:limit]


def disp_width(s):
    """终端显示宽度（中文占 2 格），用于表格对齐。"""
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def format_table(headers, rows):
    cells = [[str(c) for c in headers]] + [[str(c) for c in r] for r in rows]
    widths = [max(disp_width(row[i]) for row in cells) for i in range(len(headers))]
    lines = []
    for k, row in enumerate(cells):
        lines.append(" | ".join(c + " " * (widths[i] - disp_width(c)) for i, c in enumerate(row)))
        if k == 0:
            lines.append("-+-".join("-" * w for w in widths))
    return lines


def dist_s(values):
    """返回 mean/p50/p90/p99，不做单位换算（秒、token/step 等原始单位通用）。"""
    if not values:
        return {"mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan")}
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p99": percentile(values, 99),
    }


def dist_ms(values):
    """返回 mean/p50/p90/p99（单位 ms）。"""
    if not values:
        return {"mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan")}
    return {
        "mean": sum(values) / len(values) * 1000,
        "p50": percentile(values, 50) * 1000,
        "p90": percentile(values, 90) * 1000,
        "p99": percentile(values, 99) * 1000,
    }


class VllmBatchTest:
    def __init__(self, config):
        if not config:
            raise ValueError("config must be provided")
        self.config = config
        self.api = config["vllm_api"]
        self.model = config["model"]
        self.max_tokens = config["max_tokens"]
        self.concurrency = config["concurrency"]
        self.ignore_eos = config["ignore_eos"]
        self.test_mode = config["test_mode"]
        self.save_prefix = config["save_prefix"]
        self.mtp = config["mtp"]
        self.dataset_file = config["dataset"]
        self.rounds = config["rounds"]
        self.static_rounds = config["static_rounds"]
        self.timeout = config["timeout"]
        self.tokenizer = None

        self.headers = dict(DEFAULT_HEADERS)
        for h in config.get("headers") or []:
            if ":" not in h:
                raise ValueError(f"--header 格式应为 'Key: Value'，收到: {h}")
            k, v = h.split(":", 1)
            self.headers[k.strip()] = v.strip()
        self.no_proxy = config.get("no_proxy", False)
        self.print_detail = config.get("print_detail", False)
        self.token_source = config.get("token_source", "tokenizer")
        self._log_proxy_info()

        if config.get("tokenizer_path"):
            self._load_tokenizer(config["tokenizer_path"])
        else:
            logging.warning(
                "未指定 --tokenizer-path，输出 token 数将回退为 usage.completion_tokens"
                "（服务端不返回 usage 时再回退为流式 chunk 数，MTP 下不准）"
            )

        logging.info("init info: %s", str(self.config))

    # ------------------------------------------------------------------ utils
    def _log_proxy_info(self):
        if self.no_proxy:
            logging.info("已指定 --no-proxy：请求将忽略环境变量中的代理设置，直连 %s", self.api)
            return
        # get_environ_proxies 只设置了 no_proxy 时也会返回 {'no': ...}，那并不是真正的代理；
        # 所以用 select_proxy 判断「这个 URL 实际会用到哪个代理」
        proxies = requests.utils.get_environ_proxies(self.api)
        used = requests.utils.select_proxy(self.api, proxies)
        if used:
            used = re.sub(r"//[^@/]*@", "//***@", used)  # 隐藏代理地址里的账号密码
            logging.warning(
                "请求 %s 会经过代理 %s 转发。若出现代理返回的 502/504，"
                "可尝试加 --no-proxy，或把服务端 IP 加入 no_proxy",
                self.api,
                used,
            )

    def _load_tokenizer(self, path):
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise RuntimeError("使用 --tokenizer-path 需要安装 transformers") from e
        self.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        logging.info("tokenizer loaded from %s", path)

    def create_body(self, ques):
        lo = max(1, self.max_tokens - 100)
        hi = max(lo, self.max_tokens - 10)

        body = {
            "model": self.model,
            "stream": True,
            "max_tokens": random.randint(lo, hi),
            "messages": [{"role": "user", "content": ques}],
            "ignore_eos": self.ignore_eos,
            "temperature": 0,
            # 始终请求 usage：用于和 tokenizer 计数交叉校验 / 无词表时兜底
            "stream_options": {"include_usage": True},
        }
        net_body = {
            "model": self.model,
            "stream": True,
            "messages": [{"role": "user", "content": ques}],
            "temperature": 0,
            # "max_completion_tokens": random.randint(max(1, self.max_tokens - delta),
            #                                        self.max_tokens + delta),
        }
        return net_body if self.model.startswith("netrsn") else body

    def get_questions(self, ques_num):
        with open(self.dataset_file, encoding="utf-8-sig") as f:
            dataset = json.load(f)

        questions_list = []
        for item in dataset:
            if isinstance(item, str):
                question = item
            elif isinstance(item, dict):
                question = item.get("question")
            else:
                continue
            if question:
                questions_list.append(question)

        if not questions_list:
            raise ValueError(f"数据集里没有有效问题：{self.dataset_file}")

        # 数据量不足时循环补齐
        if len(questions_list) < ques_num:
            repeat_num = (ques_num + len(questions_list) - 1) // len(questions_list)
            questions_list = questions_list * repeat_num
        return questions_list[:ques_num]

    # ---------------------------------------------------------------- request
    def send_request(self, ques, index, results, barrier=None, warmup=False, worker=None):
        """发送一个流式请求，把结果记录(dict)写入 results[index]。

        只记录：首 chunk 时间、末 chunk 时间、完整输出文本、usage。
        token 数与增量时延在测试结束后统一计算。
        """
        rec = {"index": index, "ok": False, "warmup": warmup, "worker": worker, "text": "", "error": None}
        parts = []
        first_ts = last_ts = None
        first_chunk_chars = 0
        n_chunks = 0
        usage_tokens = None
        try:
            if barrier:
                barrier.wait()
            # 计时起点放在 barrier 之后，避免把等待其它线程的时间算进 TTFT
            start_ts = time.perf_counter()
            sess = requests.Session()
            sess.trust_env = not self.no_proxy  # --no-proxy 时忽略环境变量里的代理
            with (
                sess,
                sess.post(
                    self.api,
                    json=self.create_body(ques),
                    headers=self.headers,
                    verify=False,
                    stream=True,
                    timeout=self.timeout,
                ) as response,
            ):
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP {response.status_code}: {brief_error(response.text)}")
                # chunk_size=None：数据到达即返回，避免 512B 缓冲引入的时间戳抖动
                for raw in response.iter_lines(chunk_size=None):
                    if not raw:
                        continue
                    now = time.perf_counter()
                    line = raw.decode("utf-8", errors="replace")
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue

                    usage = data.get("usage")
                    if usage and usage.get("completion_tokens") is not None:
                        usage_tokens = usage["completion_tokens"]

                    choices = data.get("choices")
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    # 推理模型(Qwen3 等)的思考内容走 reasoning_content / reasoning 字段，
                    # 也属于生成的 token，必须计入，否则 TTFT 会被算到思考结束之后
                    text = (delta.get("reasoning_content") or delta.get("reasoning") or "") + (
                        delta.get("content") or ""
                    )
                    if not text:
                        continue
                    parts.append(text)
                    n_chunks += 1
                    if first_ts is None:
                        first_ts = now
                        first_chunk_chars = len(text)
                    last_ts = now
            end_ts = time.perf_counter()
        except Exception as e:
            logging.error("post failed, index=%s, error: %s", index, e)
            rec["error"] = str(e)
            results[index] = rec
            return 1

        if first_ts is None:
            rec["error"] = "no output token received"
            logging.error("index=%s: %s", index, rec["error"])
            results[index] = rec
            return 1

        rec.update(
            {
                "ok": True,
                "text": "".join(parts),
                "n_chunks": n_chunks,
                "first_chunk_chars": first_chunk_chars,
                "usage_tokens": usage_tokens,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "ttft": first_ts - start_ts,
                "decode_time": last_ts - first_ts,  # 首 token 之后的总增量耗时
                "e2e": end_ts - start_ts,
            }
        )
        results[index] = rec
        return 0

    # ------------------------------------------------------- post-processing
    def fill_token_counts(self, records):
        """结束后统一计数：词表重新分词 > usage > chunk 数；并计算每请求 TPOT。"""
        ok = [r for r in records if r.get("ok")]

        if self.tokenizer is not None and ok:
            bs = 256
            for i in range(0, len(ok), bs):
                batch = ok[i : i + bs]
                ids = self.tokenizer([r["text"] for r in batch], add_special_tokens=False)["input_ids"]
                for r, token_ids in zip(batch, ids):
                    r["tokenizer_tokens"] = len(token_ids)

        diffs, rel_diffs = [], []
        prefer_usage = self.token_source == "usage"
        for r in ok:
            tk, us = r.get("tokenizer_tokens"), r.get("usage_tokens")
            if tk is not None and us:
                diffs.append(tk - us)
                rel_diffs.append((tk - us) / us * 100)
            if prefer_usage and us is not None:
                r["output_tokens"] = us
                r["token_source"] = "usage"
            elif tk is not None:
                r["output_tokens"] = tk
                r["token_source"] = "tokenizer"
            elif us is not None:
                r["output_tokens"] = us
                r["token_source"] = "usage"
            else:
                r["output_tokens"] = r["n_chunks"]
                r["token_source"] = "chunks"

            n = r["output_tokens"]
            # 首 token 的产生时刻是计时起点，之后产生的是 n-1 个 token
            r["tpot"] = r["decode_time"] / (n - 1) if n > 1 else None

            # 投机平均接受步长 = 每个解码步生成的 token 数（含目标模型自己产出的那 1 个）
            #   = 增量 token 数 / 增量流式返回次数 = (n-1) / (n_chunks-1)
            # 首个 chunk 来自 prefill（1 个 token），不属于投机解码步，所以两边都要减 1
            steps = r["n_chunks"] - 1
            r["accept_len"] = (n - 1) / steps if n > 1 and steps > 0 else None

            # 字符级：首个 chunk 的字符作为计时起点，之后产生的字符数 = 总字符数 - 首 chunk 字符数
            r["output_chars"] = len(r["text"])
            r["chars_after_first"] = r["output_chars"] - r["first_chunk_chars"]
            r["tpot_char"] = r["decode_time"] / r["chars_after_first"] if r["chars_after_first"] > 0 else None

        if diffs:
            logging.info(
                "tokenizer 计数 - 服务端 usage：平均差 %.2f token（%.2f%%），最大绝对差 %d（样本 %d）；"
                "逐请求对比见 requests.csv 的 usage_tokens / tokenizer_tokens 两列",
                sum(diffs) / len(diffs),
                sum(rel_diffs) / len(rel_diffs),
                max(abs(d) for d in diffs),
                len(diffs),
            )
        return ok

    def summarize(self, records, label):
        ok = self.fill_token_counts(records)
        failed = len(records) - len(ok)
        stat = [r for r in ok if not r.get("warmup")]  # 去掉每个 worker 的首个请求
        if not stat and ok:
            logging.warning("[%s] 所有成功请求都被标记为预热，改为使用全部成功请求统计", label)
            stat = ok
        if not stat:
            logging.warning("[%s] 没有可用于统计的成功请求（失败 %d）", label, failed)
            return None

        nan = float("nan")
        ttft = [r["ttft"] for r in stat]
        e2e = [r["e2e"] for r in stat]
        tok_r = [r for r in stat if r["tpot"] is not None]
        chr_r = [r for r in stat if r["tpot_char"] is not None]
        tok_each = [r["tpot"] for r in tok_r]
        chr_each = [r["tpot_char"] for r in chr_r]
        # 汇总值 = 总增量耗时 / 总增量 token(字符)数
        tok_agg = (sum(r["decode_time"] for r in tok_r) / sum(r["output_tokens"] - 1 for r in tok_r)) if tok_r else nan
        chr_agg = (sum(r["decode_time"] for r in chr_r) / sum(r["chars_after_first"] for r in chr_r)) if chr_r else nan

        # 投机平均接受步长：汇总值 = 总增量 token 数 / 总增量流式返回次数
        acc_r = [r for r in stat if r["accept_len"] is not None]
        acc_each = [r["accept_len"] for r in acc_r]
        acc_agg = (sum(r["output_tokens"] - 1 for r in acc_r) / sum(r["n_chunks"] - 1 for r in acc_r)) if acc_r else nan

        wall = max(r["end_ts"] for r in ok) - min(r["start_ts"] for r in ok)
        total_tokens = sum(r["output_tokens"] for r in ok)
        throughput = total_tokens / wall if wall > 0 else nan
        avg_tokens = sum(r["output_tokens"] for r in stat) / len(stat)
        avg_chars = sum(r["output_chars"] for r in stat) / len(stat)

        sources = sorted({r["token_source"] for r in stat})
        t, p_tok, p_chr = dist_ms(ttft), dist_ms(tok_each), dist_ms(chr_each)
        e = dist_s(e2e)  # E2E 总时间：秒
        dec = dist_s([r["decode_time"] for r in stat])  # 增量总耗时（首 token 到末 token）：秒
        acc = dist_s(acc_each)  # 投机平均接受步长：token/step

        def f3(v):
            return "nan" if v is None or v != v else f"{v:.3f}"

        rows = [
            ["首字时延 TTFT", "ms", f3(t["mean"]), f3(t["p50"]), f3(t["p90"]), f3(t["p99"]), "-"],
            [
                "增量时延 token级",
                "ms/token",
                f3(p_tok["mean"]),
                f3(p_tok["p50"]),
                f3(p_tok["p90"]),
                f3(p_tok["p99"]),
                f3(tok_agg * 1000),
            ],
            [
                "增量时延 字符级",
                "ms/char",
                f3(p_chr["mean"]),
                f3(p_chr["p50"]),
                f3(p_chr["p90"]),
                f3(p_chr["p99"]),
                f3(chr_agg * 1000),
            ],
            ["增量总耗时", "s", f3(dec["mean"]), f3(dec["p50"]), f3(dec["p90"]), f3(dec["p99"]), "-"],
            ["端到端 E2E", "s", f3(e["mean"]), f3(e["p50"]), f3(e["p90"]), f3(e["p99"]), "-"],
        ]
        if self.mtp:
            rows.append(
                [
                    "投机平均接受步长",
                    "token/step",
                    f3(acc["mean"]),
                    f3(acc["p50"]),
                    f3(acc["p90"]),
                    f3(acc["p99"]),
                    f3(acc_agg),
                ]
            )
        logging.info("--------- %s result ---------", label)
        print("\n".join(format_table(["指标", "单位", "mean", "P50", "P90", "P99", "汇总值"], rows)))
        print("说明：mean/P50/P90/P99 为按请求统计；汇总值 = 总增量耗时 / 总增量 token(字符)数。")
        if self.mtp:
            print(
                "      投机平均接受步长 = 总增量 token 数 / 总增量流式返回次数，即每个解码步生成的 token 数"
                "（含目标模型自己产出的 1 个，= 1 + 平均接受的草稿 token 数）。"
            )
        print(
            f"请求数: 总 {len(records)} | 成功 {len(ok)} | 失败 {failed} | 参与统计 {len(stat)} "
            f"{'(每个 worker 首个请求不计) ' if len(stat) < len(ok) else ''}"
            f"| token 来源: {','.join(sources)}"
        )
        print(
            f"平均输出: {avg_tokens:.1f} token / {avg_chars:.1f} 字符 每请求 | "
            f"总输出 {total_tokens} token | 墙钟 {wall:.1f}s | 吞吐 {throughput:.2f} token/s"
        )
        sys.stdout.flush()

        if self.print_detail:
            drows = []
            for r in sorted(ok, key=lambda x: x["index"]):
                drows.append(
                    [
                        r["index"] if not r.get("warmup") else f"{r['index']}*",
                        f3(r["ttft"] * 1000),
                        f3(r["tpot"] * 1000 if r["tpot"] else None),
                        f3(r["tpot_char"] * 1000 if r["tpot_char"] else None),
                        f3(r["decode_time"]),
                        f3(r["e2e"]),
                        r["output_tokens"],
                        r["output_chars"],
                        r["n_chunks"],
                        f3(r["accept_len"]),
                    ]
                )
            print("逐请求明细（* 表示预热请求，不参与统计）：")
            print(
                "\n".join(
                    format_table(
                        [
                            "idx",
                            "TTFT(ms)",
                            "增量(ms/token)",
                            "增量(ms/char)",
                            "增量总耗时(s)",
                            "E2E(s)",
                            "tokens",
                            "chars",
                            "流式返回次数",
                            "接受步长",
                        ],
                        drows,
                    )
                )
            )
            sys.stdout.flush()

        return {
            "label": label,
            "requests_total": len(records),
            "requests_ok": len(ok),
            "requests_failed": failed,
            "requests_in_stat": len(stat),
            "token_source": ",".join(sources),
            "ttft_ms": t,
            "tpot_token_ms": p_tok,
            "tpot_token_total_ms": tok_agg * 1000,
            "tpot_char_ms": p_chr,
            "tpot_char_total_ms": chr_agg * 1000,
            "decode_total_s": dec,
            "e2e_s": e,
            "accept_len": acc,
            "accept_len_total": acc_agg,
            "avg_output_tokens": avg_tokens,
            "avg_output_chars": avg_chars,
            "total_output_tokens": total_tokens,
            "wall_time_s": wall,
            "throughput_tokens_per_s": throughput,
        }

    # ------------------------------------------------------------------ modes
    def static_batch(self, round_id=0):
        logging.info("start static batch (round %d)", round_id)
        n = self.concurrency
        questions = self.get_questions(n)
        results = [None] * n
        barrier = Barrier(n)

        threads = [
            threading.Thread(target=self.send_request, args=(questions[i], i, results, barrier)) for i in range(n)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        records = [r for r in results if r is not None]
        return self.summarize(records, f"static batch #{round_id}")

    def continuous_batch(self):
        logging.info("start continuous batch")
        questions = self.get_questions(self.concurrency * self.rounds)
        total_questions = len(questions)
        question_queue = Queue()
        for i, q in enumerate(questions):
            question_queue.put((i, q))
        logging.info("len question is %d", total_questions)

        results = [None] * total_questions

        # ===== progress =====
        completed = 0
        progress_lock = threading.Lock()
        progress_start = time.perf_counter()

        def update_progress():
            nonlocal completed
            with progress_lock:
                completed += 1
                elapsed = time.perf_counter() - progress_start
                percent = completed / total_questions * 100
                speed = completed / elapsed if elapsed > 0 else 0.0
                eta = (total_questions - completed) / speed if speed > 0 else 0.0
                sys.stdout.write(
                    f"\r[progress] {completed}/{total_questions} ({percent:6.2f}%) | "
                    f"elapsed: {elapsed:8.1f}s | speed: {speed:6.2f} req/s | ETA: {eta:8.1f}s"
                )
                sys.stdout.flush()
                if completed == total_questions:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

        def worker(thread_index):
            time.sleep(random.uniform(*CB_RANDOM_TIME))
            is_first = True  # 每个 worker 的首个请求视为预热/爬坡，不参与统计
            while True:
                try:
                    idx, question = question_queue.get_nowait()
                except Empty:
                    break
                try:
                    self.send_request(
                        question,
                        idx,
                        results,
                        warmup=(is_first and self.rounds > 1),  # rounds=1 时每个 worker 只发 1 个请求，不能再剔除
                        worker=thread_index,
                    )
                finally:
                    is_first = False
                    update_progress()

        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = [executor.submit(worker, i) for i in range(self.concurrency)]
            for fut in futures:
                fut.result()  # 让 worker 内未捕获的异常暴露出来

        records = [r for r in results if r is not None]
        summary = self.summarize(records, "continuous batch")
        self.save_results(records, summary)

    def save_results(self, records, summary):
        """结果保存为 CSV（utf-8-sig，Excel 直接打开中文不乱码）：
        {prefix}_requests.csv  逐请求指标（ttft 与每 token/字符增量为 ms；E2E 与增量总耗时为 s）
        {prefix}_outputs.csv   逐请求完整输出文本
        {prefix}_summary.csv   汇总统计
        """
        out_dir = os.path.dirname(os.path.abspath(self.save_prefix))
        os.makedirs(out_dir, exist_ok=True)  # 结果目录不存在则创建

        def ms(v):
            return "" if v is None else round(v * 1000, 4)

        def sec(v):
            return "" if v is None else round(v, 6)

        def rnd(v):
            return "" if v is None or v != v else round(v, 4)

        with open(f"{self.save_prefix}_requests.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "index",
                    "worker",
                    "warmup",
                    "ok",
                    "error",
                    "ttft_ms",
                    "incremental_ms_per_token",
                    "incremental_ms_per_char",
                    "e2e_s",
                    "decode_time_s",
                    "output_tokens",
                    "output_chars",
                    "first_chunk_chars",
                    "n_chunks",
                    "token_source",
                    "usage_tokens",
                    "tokenizer_tokens",
                    "accept_len",
                ]
            )
            for r in records:
                w.writerow(
                    [
                        r["index"],
                        r.get("worker"),
                        r.get("warmup"),
                        r.get("ok"),
                        r.get("error") or "",
                        ms(r.get("ttft")),
                        ms(r.get("tpot")),
                        ms(r.get("tpot_char")),
                        sec(r.get("e2e")),
                        sec(r.get("decode_time")),
                        r.get("output_tokens", ""),
                        r.get("output_chars", ""),
                        r.get("first_chunk_chars", ""),
                        r.get("n_chunks", ""),
                        r.get("token_source", ""),
                        r.get("usage_tokens", "") if r.get("usage_tokens") is not None else "",
                        r.get("tokenizer_tokens", "") if r.get("tokenizer_tokens") is not None else "",
                        rnd(r.get("accept_len")),
                    ]
                )

        with open(f"{self.save_prefix}_outputs.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["index", "ok", "output_tokens", "output_chars", "text"])
            for r in records:
                w.writerow(
                    [r["index"], r.get("ok"), r.get("output_tokens", ""), r.get("output_chars", ""), r.get("text", "")]
                )

        if summary:
            with open(f"{self.save_prefix}_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                w.writerow(["metric", "unit", "mean", "p50", "p90", "p99", "total_or_value"])
                for name, unit, d, agg in (
                    ("ttft", "ms", summary["ttft_ms"], None),
                    ("incremental_per_token", "ms/token", summary["tpot_token_ms"], summary["tpot_token_total_ms"]),
                    ("incremental_per_char", "ms/char", summary["tpot_char_ms"], summary["tpot_char_total_ms"]),
                    ("incremental_total_time", "s", summary["decode_total_s"], None),
                    ("e2e", "s", summary["e2e_s"], None),
                ):
                    w.writerow([name, unit, rnd(d["mean"]), rnd(d["p50"]), rnd(d["p90"]), rnd(d["p99"]), rnd(agg)])
                if self.mtp:
                    d = summary["accept_len"]
                    w.writerow(
                        [
                            "spec_accept_length",
                            "token/step",
                            rnd(d["mean"]),
                            rnd(d["p50"]),
                            rnd(d["p90"]),
                            rnd(d["p99"]),
                            rnd(summary["accept_len_total"]),
                        ]
                    )
                for k in (
                    "requests_total",
                    "requests_ok",
                    "requests_failed",
                    "requests_in_stat",
                    "token_source",
                    "avg_output_tokens",
                    "avg_output_chars",
                    "total_output_tokens",
                    "wall_time_s",
                    "throughput_tokens_per_s",
                ):
                    v = summary[k]
                    w.writerow([k, "", "", "", "", "", rnd(v) if isinstance(v, float) else v])
        logging.info("results saved to directory: %s", out_dir)
        logging.info("  %s_requests.csv / _outputs.csv / _summary.csv", os.path.basename(self.save_prefix))

    def run(self):
        if self.test_mode == "static_batch":
            for i in range(1, self.static_rounds + 1):
                self.static_batch(i)
        elif self.test_mode == "continuous_batch":
            self.continuous_batch()
        else:
            raise ValueError(f"unknown test_mode: {self.test_mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--input-token", type=int, required=True)
    parser.add_argument("--output-token", type=int, required=True)
    parser.add_argument("--mtp", action="store_true", default=False)
    parser.add_argument(
        "--tokenizer-path", type=str, default=None, help="模型词表/tokenizer 目录，用于结束后对完整输出文本重新分词计数"
    )
    parser.add_argument("--dataset", type=str, default="qwen_in4k_out4k_200.json")
    parser.add_argument("--ip", type=str, default="127.0.0.1", help="服务端 IP / 主机名")
    parser.add_argument("--port", type=int, default=30000, help="服务端端口")
    parser.add_argument("--model", type=str, default="Qwen3.6-27B")
    parser.add_argument("--mode", choices=["continuous_batch", "static_batch"], default="continuous_batch")
    parser.add_argument("--rounds", type=int, default=10, help="连续批次：总请求数 = concurrency * rounds")
    parser.add_argument("--static-rounds", type=int, default=5, help="静态批次：重复执行的轮数")
    parser.add_argument("--timeout", type=float, default=3600, help="单次 socket 读超时(秒)，防止服务端卡死时永久挂起")
    parser.add_argument(
        "--header",
        action="append",
        default=None,
        help="额外/覆盖的请求头，格式 'Key: Value'，可重复。默认已带 Content-Type 和 Inference-Type: stream",
    )
    parser.add_argument(
        "--no-proxy", action="store_true", default=False, help="忽略环境变量中的 http_proxy/https_proxy，直连服务端"
    )
    parser.add_argument(
        "--token-source",
        choices=["tokenizer", "usage"],
        default="tokenizer",
        help="token 数以谁为准：tokenizer=用词表对输出文本重新分词(默认)；"
        "usage=服务端返回的 completion_tokens(精确值)。两者都会记录并对比",
    )
    parser.add_argument(
        "--print-detail",
        action="store_true",
        default=False,
        help="结束后额外打印逐请求明细（TTFT/增量/E2E/token数/字符数）",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None, help="结果目录，默认 ./results/<时间戳>/，目录不存在会自动创建"
    )
    parser.add_argument(
        "--save-prefix", type=str, default=None, help="结果文件名前缀（位于结果目录内），默认按 输入/输出/并发 自动生成"
    )
    args = parser.parse_args()

    cfg = dict()
    host = f"[{args.ip}]" if ":" in args.ip else args.ip  # 兼容 IPv6 地址
    cfg["vllm_api"] = f"http://{host}:{args.port}/v1/chat/completions"
    cfg["model"] = args.model
    cfg["concurrency"] = args.concurrency
    cfg["test_mode"] = args.mode
    cfg["dataset"] = args.dataset
    cfg["rounds"] = args.rounds
    cfg["static_rounds"] = args.static_rounds
    cfg["timeout"] = args.timeout
    cfg["tokenizer_path"] = args.tokenizer_path
    cfg["headers"] = args.header
    cfg["no_proxy"] = args.no_proxy
    cfg["print_detail"] = args.print_detail
    cfg["token_source"] = args.token_source
    # 结果目录：默认 ./results/<启动时间戳>/，不存在会在保存时自动创建
    out_dir = args.output_dir or os.path.join("results", datetime.now().strftime("%Y%m%d-%H%M%S"))
    file_prefix = args.save_prefix or (
        f"qwen3p6_w8a8_dp1tp4_{args.input_token}_{args.output_token}_bs{args.concurrency}"
        + ("_mtp" if args.mtp else "")
    )
    cfg["save_prefix"] = os.path.join(out_dir, file_prefix)
    cfg["max_tokens"] = args.output_token
    cfg["ignore_eos"] = True
    cfg["mtp"] = args.mtp
    VllmBatchTest(config=cfg).run()
