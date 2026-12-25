# 统一性能测试

本目录是 openPangu 2.0 Flash 在四卡 910B4 上的统一性能测试入口。后续性能对比都使用这里的脚本和数据集，不再新增其他测速入口。

| 文件 | 作用 |
|---|---|
| bench.sh | 封装好的入口，固定输入 8192 token、输出 8192 token |
| perfest.py | 流式压测脚本，发送请求并统计首字时延、增量时延、端到端时延和吞吐 |
| in8k_out8k_200.json | 测试集，200 条问题，每条输入恰好 8192 个 token |

## 运行

先用 [启动与停止](../serve/README.md) 在宿主机启动服务，再进入项目容器运行。命令在容器内执行。

```bash
bash /project/src/vllm-ascend/script/perf/bench.sh            # 并发 8，1 轮，端口 18082
bash /project/src/vllm-ascend/script/perf/bench.sh 8 10       # 并发 8，10 轮，共 80 个请求
bash /project/src/vllm-ascend/script/perf/bench.sh 4 1 18085  # 并发 4，1 轮，端口 18085
```

三个位置参数依次是并发、轮数和服务端口。总请求数等于并发乘以轮数。服务的 `--max-num-seqs` 是 8，并发不要超过 8。并发乘以轮数不要超过 200，超出后测试集会循环复用。

每次运行在 `OUT_DIR` 下生成三个文件：`<前缀>_requests.csv` 保存逐请求指标，`<前缀>_outputs.csv` 保存逐请求输出文本，`<前缀>_summary.csv` 保存汇总指标。前缀由并发、轮数和启动时间组成。

## 可选环境变量

| 变量 | 默认值 | 说明 |
|---|---|---|
| TOKENIZER | /project/weights/openPangu-2.0-Flash-W4A8-ssz | 模型词表目录，用于对输出文本重新分词 |
| TOKEN_SOURCE | usage | 输出 token 数的来源，取 usage 或 tokenizer |
| MTP | 1 | 取 1 时在汇总里增加投机平均接受步长，服务不带投机解码时设为 0 |
| OUT_DIR | /tmp/perfest/results | 结果目录 |
| MODEL | openpangu-flash | 请求里的模型名，需与服务启动时的 `--served-model-name` 一致 |

## 读结果时的注意事项

- 轮数大于 1 时，每个并发线程的首个请求作为预热，不计入统计。参与统计的请求数等于总请求数减去并发数。
- 每个请求的输出长度是强制指定的：脚本设置 `ignore_eos`，`max_tokens` 在 8092 到 8182 之间随机取值。
- 输出 token 数默认取服务端返回的 `usage.completion_tokens`，这是精确值。脚本同时会用词表对输出文本重新分词。实测中部分请求的重新分词结果明显少于实际生成的 token 数，因此 token 级指标以 usage 为准。两个计数都记录在 `requests.csv` 里，差值过大时建议查看 `_outputs.csv` 中的输出文本。
- 汇总表里的 mean、P50、P90、P99 按请求统计，汇总值等于总增量耗时除以总增量 token 数。
- 客户端并发不等于引擎的实际批大小。

## 与其他脚本的关系

[debug/run_8k.sh](../debug/README.md#novels) 使用中文小说续写数据，并在结束时登记历史记录。`debug/bench_pilot.sh` 和 `debug/run_bs8_full.sh` 使用合成负载。这些脚本保留，用于续写场景和历史复现，不做统一的性能对比。

## 测试集

测试集里的每条问题由若干段英文技术文档和一个结尾提问组成。每条问题按模型的 chat template 渲染后，输入长度恰好是 8192 个 token。各条问题的段落顺序随机打乱，200 条中有 197 条的前 200 个字符互不相同，这样设计是为了减少开启前缀缓存时不同请求之间的相互命中。
