# openPangu 2.0 Flash · 四卡 910B4

本目录对应 vLLM 与 vLLM Ascend 0.30.0 的 proj/openpangu2-flash-910b4 分支。服务使用已导出的 ModelSlim W4A8 权重。请先阅读 [启动与停止](serve/README.md)。

| 入口 | 运行位置 | 用途 |
|---|---|---|
| serve/openpangu.sh | 宿主机 | 打印配置、启动、检查、停止和重启 |
| debug/serve_probe.sh | 宿主机 | 使用同一启动器，额外打开 torch_npu profiler |
| debug/check_launcher.py | 本地或宿主机 | 不访问设备，核对双拓扑、整图尺寸、参数与错误处理 |
| [perf/bench.sh](perf/README.md) | 容器 | 统一性能测试：固定 8K 输入测试集，每个请求输出 8K，汇总首字时延、增量时延、端到端时延和吞吐 |
| [debug/run_8k.sh](debug/README.md#novels) | 容器 | 中文小说续写，BS8 8192/8192 开发 16 条、正式 64 条，逐条落盘 |
| [debug/](debug/README.md) | 见说明 | 生成质量、MTP、分块预填、短测、采集、离线对比和单算子验证 |

在仓库根目录运行下列命令查看实际传给 vLLM 的参数。它们不会启动服务。

```bash
bash script/serve/openpangu.sh config
bash script/debug/serve_probe.sh config
python3 script/debug/check_launcher.py
```

默认 TP4、DP1、EP4，异步调度关闭，分块预填开启。每个调度步最多 4096 个 token，预算由整批共享。8K 提示单独占用预算时至少需要 2 步，混合解码时可能更多。MTP3 下每个请求验证 4 个位置，解码按 4、8、16、32 捕获。日常开发使用短测，Profiling 和正式测速分开。性能对比统一使用 [perf/bench.sh](perf/README.md) 和它自带的数据集。
