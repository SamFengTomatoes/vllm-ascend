# 短测、采集和离线分析

使用 [正式启动说明](../serve/README.md) 的项目布局。调测工具按 4–7 卡、18082 端口和默认权重路径编写。仅在本项目的容器中发送请求。下列宿主机命令从项目根执行。

## 1. 生成质量与压测

正式服务健康后执行。开发单批 8 条，需观察补位时显式改为 16 条短请求。probe_natural.py 逐条落盘问题、答案、token ID 和结束原因，末行给出本轮接受与草稿 token 数。随机输入、贪心和忽略 EOS 容易出现循环，不能用合成接受率代表自然对话。

```bash
cd /kvcachepool/part1/openpangu2-flash-910b4
d=/project/src/vllm-ascend/script/debug
run=(docker exec -e ASCEND_VISIBLE_DEVICES=4,5,6,7 openpangu2-flash-910b4-dev)
"${run[@]}" python3 -u "$d/probe_natural.py" >"$(mktemp logs/natural.XXXXXX)"
"${run[@]}" bash "$d/bench_pilot.sh"
```

bench_pilot.sh 默认 8 条 64 输入、8 输出。容器内 PILOT_INPUT 可选 64 或 8192，PILOT_OUTPUT 可选 8、128、256 或 8192，PILOT_COUNT 可选 8、16 或 64。使用 vllm bench serve，最多 8 个在途，种子 20261224。输出目录 logs/bs8-pilot.* 包含 before、after、window、versions、bench.log。完整结束后 pilot.json 含 generated_texts。中途停止不会写入该 JSON。

- probe_api.py 检查首 token 和重复请求，可选 --cross-page。probe_chat.py 验证两轮流式问答。probe_context.py --total 8192 检查检索，可改为 131072。
- probe_mtp.py 检查多种批次和投机计数。check_mtp_prefix.py 对照逐前缀重算。check_repeat.py --only-api 只查接口，逐层对照需要新启 PROFILE=trace 并使用 trace_flash.py。
- 宿主机执行 read_bs8_window.py 或 decode_windows.py，参数为一次 bench 目录。audit_bs8_timing.py 用于成功的 16 或 64 条双 8192 长测。decode_graph_counts.py 接收服务日志和可选 --begin、--end 行号。
- run_bs8_full.sh 需要显式指定 16 或 64，verify_and_run64.sh 需要 --full-acceptance。这两个宿主机入口仅用于另行安排的长测。64 条用例需预先生成 logs/requests64.jsonl。

## 2. 复现 8K Profiling

先停止同端口的正式服务。下列命令在宿主机运行，使用新的日志编号。serve_probe.sh 是宿主机入口，复用正式启动器检查设备，采集时使用相同调度参数。服务日志仍由 logs/openpangu-18082.log 记录。

```bash
set -eu
cd /kvcachepool/part1/openpangu2-flash-910b4
dbg=src/vllm-ascend/script/debug
launcher="$dbg/serve_probe.sh"
tag=$(date +%Y%m%d%H%M%S)
run=(docker exec -e ASCEND_VISIBLE_DEVICES=4,5,6,7 openpangu2-flash-910b4-dev)
bash "$launcher" start
for i in $(seq 1 90); do
    if bash "$launcher" health 2>/dev/null; then break; fi
    sleep 5
done
bash "$launcher" health
"${run[@]}" bash -lc '
    set -eu
    cd /project/src/vllm-ascend/script/debug
    export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONPATH="/project/runtime:${PYTHONPATH:-}"
    manifest=/project/logs/requests64.jsonl
    if [[ ! -s $manifest ]]; then python3 manifest_bs8.py "$manifest"; fi
    python3 -u profile_bs8.py both --manifest "$manifest"
' >"logs/bs8-prof$tag.log"
"${run[@]}" python3 -u "/project/$dbg/probe_natural.py" >"logs/natural$tag.jsonl"
"${run[@]}" python3 -u "/project/$dbg/check_mtp_prefix.py" >"logs/prefix$tag.log"
bash "$launcher" stop
"${run[@]}" bash -lc 'cd /project && OMP_NUM_THREADS=1 python3 "$1" "$2" --rank 0' \
    _ "/project/$dbg/analyse_profile.py" "logs/bs8-prof$tag.log"
echo "$tag"
```

manifest_bs8.py 复现固定种子的 64 条输入摘要。profile_bs8.py 只发送独立预热及 8 条生成请求，支持 inputs、prefill、decode、both。both 采集 8192 输入、256 输出，确认 65536 个输入 token 已处理、8 条运行且无等待后开启解码采集。profile_decode.py 用于更短的图回放探测。

analyse_profile.py 根据日志定位 logs/npu-profile 的指定 rank，必要时在容器内离线解析，--rank 可选 0 至 3。summarize_profile.py 可直接汇总指定目录内的 kernel_details.csv。宿主机项目根执行以下命令对比两次 both 采集，编号需替换为实际 tag。

```bash
python3 src/vllm-ascend/script/debug/compare_rope.py 24 25
```

每 92 次 HcPre 对应主干 46 层。首末开始时间跨度、相邻两轮间隔及设备任务累计时长各自独立。请用未采集时的端到端压测验收 TTFT 和 TPOT。

## 3. 独立实验

- check_launcher.py 无需容器。bench_rope.py、bench_hc_post.py、bench_ring.py 比较 NPU 单算子耗时。probe_ring.py、probe_stage.py、probe_triton_ring.py 验证状态页、回退和预填。probe_sparse.py 和 probe_verify_sfa.py 验证稀疏注意力。使用 verify_devices.py 核对映射。仅在服务退出、逐卡复查健康与空闲、设置运行时及 custom_transformer 环境后在容器中运行。
- offline_*.py 是需要显式指定文件的 pytest 用例，避免普通 CI 自动收集真实权重实验。用例依赖对应的 BF16 快照、导出权重、ModelSlim 和 /project/artifacts 目录。offline_stream.py 生成基准 logits 后才能运行 offline_export_logits.py。offline_slim.py 生成冒烟样本后才能运行 offline_w4a8_npu.py。compare_quality.py 对齐逐层参考实现。openpangu_w4a8.yaml 用于检查候选量化范围。

## align

仅作功能回归。保持两仓配套、同一卡组和 0.85，先确认设备空闲。以下命令在宿主机项目根执行。先分别核对两仓工作区干净和提交，再拉取。若容器内 runtime 为独立副本，先核实实际导入文件与项目源码一致。

```bash
cd /kvcachepool/part1/openpangu2-flash-910b4
export CONTAINER=openpangu2-flash-910b4-dev CARDS=4,5,6,7 TP=4 PROFILE=mtp PORT=18082
d=/project/src/vllm-ascend/script/debug
s=src/vllm-ascend/script/serve/openpangu.sh
run=(docker exec -e ASCEND_VISIBLE_DEVICES="$CARDS" -e PYTHONPATH=/project/runtime "$CONTAINER")
for repo in src/vllm src/vllm-ascend; do
  git -C "$repo" status -sb
  git -C "$repo" rev-parse HEAD
done
```

下列检查只在两个版本核实完毕且服务尚未启动时运行。设备有进程或状态不明即退出。先检查常规 Python 路径、真实 NPU 跨页复制和图回放，再启动模型。

```bash
(
  set -euo pipefail
  for id in 4 5 6 7; do
    timeout 10 npu-smi info -i "$id" -t proc-mem | grep -q 'No process in device'
  done
  "${run[@]}" bash -lc 'cd /project/src/vllm && python3 -m pytest -q tests/model_executor/layers/test_openpangu_{align,v2}.py'
  "${run[@]}" bash -lc 'cd /project/src/vllm-ascend && python3 -m pytest -q tests/ut/patch/worker/test_openpangu_align.py'
  "${run[@]}" bash -lc 'export PYTHONPATH=/project/runtime:$PYTHONPATH; python3 "$1/probe_align_npu.py" && python3 "$1/probe_ring.py"' _ "$d"
)
```

两次启动分别执行以下命令。第一轮使用 PREFIX_CACHING=0，第二轮使用 1。保留同一个 tag。每轮看到 health 返回 ready 后再运行下面的探针。服务仅供本次测试独占，停止前核对启动日志和 PID。若启动失败先检查日志，禁止停用其他服务。

```bash
tag=align-tp$TP-$(date +%Y%m%d-%H%M%S)
export PREFIX_CACHING=0
bash "$s" config && bash "$s" start
# 等待服务就绪
bash "$s" health && "${run[@]}" python3 -u "$d/probe_prefix.py" --port "$PORT" --out "/project/logs/$tag-cold.jsonl"
bash "$s" stop
export PREFIX_CACHING=1
bash "$s" config && bash "$s" start
# 等待服务就绪
bash "$s" health && "${run[@]}" python3 -u "$d/probe_prefix.py" --port "$PORT" --baseline "/project/logs/$tag-cold.jsonl" --out "/project/logs/$tag-align.jsonl"
bash "$s" stop
```

每组固定 8 请求、每条 8 个输出，完整请求响应逐条保存，拒绝覆盖已有文件。先过 127、128、129 边界，再预填共享 2048 token 的 A，双请求并发分叉 A/B，复读 A，最后一条 2174 输入跨 2176 边界。预期短输入和整块 128 无命中，四条长复用请求各命中 2048，检查实际命中数及每条输出 ID 与关闭缓存对照一致。出现偏差先保留两组原文、首个差异位置、调度分块和投机接受日志，另用 PROFILE=graph 缩小范围。检查主干与草稿回放日志、缓存容量和有无抢占。TP=2 时为每个 DP 引擎分别指定 --rank 0 或 --rank 1，两组使用同一个 rank，使用不同的输出文件。此用例不测吞吐或 128K 容量。
