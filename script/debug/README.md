# 短测、采集和离线分析

[绑核 A/B 与 Omni 算子入口](overnight/README.md) · [定位交接](OVERNIGHT.md)

[openPangu 异步 MTP 首层 NaN 排查](MTP_NAN.md) · [BF16 四点探针](probe_mtp_boundary.py) · CPU 自检、内网接线、三组对照和故障判读。

使用 [正式启动说明](../serve/README.md) 的项目布局。调测工具按 4–7 卡、18082 端口和默认权重路径编写。仅在本项目的容器中发送请求。下列宿主机命令从项目根执行。

## 1. 生成质量与压测

性能对比统一使用 [perf/bench.sh](../perf/README.md)。本节的 [真实续写 8K/8K](#novels) 用于续写场景和历史登记，bench_pilot.sh 和 run_bs8_full.sh 仅供历史合成负载复现。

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
- 宿主机执行 read_bs8_window.py 或 decode_windows.py，参数为一次 bench 目录。audit_bs8_timing.py 用于成功的 16 或 64 条双 8192 长测。decode_graph_counts.py 仅用于历史开启 --cudagraph-metrics 的日志，可传 --begin、--end 行号。本分支启动器已注释图分发统计。
- run_bs8_full.sh 需要显式指定 16 或 64，verify_and_run64.sh 需要 --full-acceptance。这两个宿主机入口仅用于另行安排的长测。64 条用例需预先生成 logs/requests64.jsonl。

## 2. 复现 8K Profiling

同步 MTP3 块表对照在宿主机用 `PACK_BLOCK_TABLES=0` 和 `PACK_BLOCK_TABLES=1` 分别启动，默认值为 1。两组都跳过空填充。仅满批且同形的非环形直连表合并提交，组数、调度、页分配和地址语义不变。比较满批 8×4 行的完整步骤，核对 H2D 次数和 CPU 事件，另查缩批、补位、跨 128 边界及前缀恢复。压测用同一份 16 条真实小说和相同权重，TP4EP4、0.85、MNBT 4096、全图解码、paired、sink 和前缀 all 保持一致。

需要查栈时可用 `PROFILE_STACK=1 bash script/debug/serve_probe.sh config` 预览参数，确认后将 config 换成 start。该选项走 Ascend 的 with_modules，先检查 trace 中的 Python 事件和调用链。用不带栈的独立采集比较设备任务，端到端复测用正式入口关闭 NPUPROFILE。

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

每组固定 8 请求、每条 8 个输出，完整请求响应逐条保存，拒绝覆盖已有文件。先过 127、128、129 边界，再预填共享 2048 token 的 A，双请求并发分叉 A/B，复读 A，最后一条 2174 输入跨 2176 边界。预期短输入和整块 128 无命中，四条长复用请求各命中 2048，检查实际命中数及每条输出 ID 与关闭缓存对照一致。出现偏差先保留两组原文、首个差异位置、调度分块和投机接受日志，另用 PROFILE=graph 缩小范围。检查缓存容量和有无抢占，另用设备 trace 核对主干与草稿回放。TP=2 时为每个 DP 引擎分别指定 --rank 0 或 --rank 1，两组使用同一个 rank，使用不同的输出文件。此用例不测吞吐或 128K 容量。

## novels

开发性能验收与正式验收均要求 BS8 持续补位，每条 8192 输入、8192 输出，平均 TTFT ≤ 1500 ms、TPOT ≤ 14 ms。开发 16 请求，正式 64 请求。服务由 [启动器](../serve/README.md) 单独启动，先确认无其他流量、图回放正常。前缀缓存允许开启，A/B 用同一份输入和开关，分别重启服务，防止第二轮直接复用第一轮的 KV。记录实际命中率。长续写是固定输出压力测试，忽略 EOS。自然停止与回答质量另验。

在项目容器 /project 中执行。先准备语料，预处理不启动推理。已准备好的数据目录可重复使用，脚本拒绝覆盖。

```bash
cd /project
raw=$(mktemp -d /project/logs/novels-8k.XXXXXX)
for id in 24264 23962; do
    curl -fsSL --retry 2 "https://www.gutenberg.org/cache/epub/$id/pg$id.txt" -o "$raw/pg$id.full"
done
runner=/project/src/vllm-ascend/script/debug/run_8k.sh
bash "$runner" prepare "$raw"
# 服务就绪后单独选择一种规模
bash "$runner" dev "$raw/prepared"
# 正式验收时另行执行
# bash "$runner" formal "$raw/prepared"
```

语料来自 Project Gutenberg 的[紅樓夢](https://www.gutenberg.org/ebooks/24264)和[西遊記](https://www.gutenberg.org/ebooks/23962)，各 32 段。原文版本和部署 tokenizer 按 SHA256 锁定，如源文件已更新请使用已校验的缓存。去除头尾信息，从第一回开始各分 33 个不重叠区间。固定种子 20261225 打散并交替取样，预留独立预热片段。按模型聊天模板渲染一次，按字符边界裁剪并重新分词。校验每条长度及首 128 个 token 去重。预热独立 8192 输入、8 输出，不进入计时窗口。

使用 vLLM 0.30.0 官方 vllm bench serve Python CLI，custom 数据集，关闭打乱和重复采样，request-rate inf、max-concurrency 8。只在官方 openai 请求完成后额外记录响应，不改变请求发送、限流和计时。每轮 logs/novel-{dev,formal}.* 独立目录保存启动命令、版本、校验值、预热、命令、输入清单、原始指标和窗口采样。responses.jsonl 逐条保存生成原文、实际长度、错误及时间，中止时已完成的请求可查。pilot.json 含完整统计，summary.json 含 TTFT、TPOT 均值和 P95/P99、逐次补位间隔、吞吐、命中、抢占和重复尾段。核对 window 中运行和等待序列，分析填充、持续补位和排空，客户端并发不等于引擎批大小。

实际长度、错误、并发、输出原文或计数不一致均不能通过。两项均值都达标才满足性能阈值。开发阶段若有完全重复的尾段，quality_note 单列 TAIL_LOOP，保留全长计时。即使性能通过也不代表生成质量通过。正式阶段两项均值达标且出现尾段循环时仍返回 REVIEW。不能据此认定自然场景投机收益。异常或未达标返回非零。16 条通过仅代表开发结果，正式报告使用 64 条。不要用较短输入、缩短输出、合成重复提示或 profiler 数据代替验收。

### 复核投机接受率和重复输出

运行结束后在容器内指定该轮实际结果目录。此步骤仅分析保存的计数和原文，不发送请求。

```bash
cd /project
result_dir=${RESULT_DIR:?请设置本轮结果目录的绝对路径}
python3 src/vllm-ascend/script/debug/audit_mtp_8k.py "$result_dir" > "$result_dir/mtp_audit.json"
```

先扣除预热，按所有引擎的总接受 token 数除以总草稿 token 数。每个位置的通过率以草稿轮数为分母。三位置接受数之和须与总接受数相符，逐项与官方 CLI 对账。output_quarters 按全服务累计输出的四分位切分到最接近的后一个采样点。不同请求并发，无法从该窗口反推单个请求的接受率。

texts 记录每条全文、首尾各 2048 字符中长度为 32 的重叠子串重复比例。0 表示没有重复子串，1 附近表示高度重复。另报末尾约 1024 字符内是否有短周期完全循环。强制忽略 EOS 可能在自然结束后继续生成。需结合原文核实，不能只看接受率判断模型表现。

### 每次运行自动登记

从本项目主分支的 run_8k.sh 启动压测。dev 和 formal 都在退出时自动写入 /project/logs/novel-8k-history/ 下的 PERFORMANCE.md、PERFORMANCE.csv 和 records/。prepare 不发请求、不写表。设置 EXPERIMENT_NOTE 记录目的与额外差异，容器内 ASCEND_VISIBLE_DEVICES 需与服务实际卡号相同。备注不放密钥、用户请求或其他隐私内容。示例为在已经启动并验证正常的服务上执行一次开发测量。

```bash
cd /project
export EXPERIMENT_NOTE='TP4EP4 基线，关闭前缀缓存'
bash src/vllm-ascend/script/debug/run_8k.sh dev /project/logs/novels-8k.TOCvPj/prepared
```

每个运行目录对应一行。运行编号、UTC 时间、均值、分位数、吞吐、投机接受率、尾段循环、缓存、并行布局、预算、图模式、数据校验值和运行版本来自原始文件。融合开关取自服务参数，推理版本取第三个提交，压测版本取第二个。确认实际内核请查看独立的设备 trace。每轮独立保留完整命令和原始日志路径。更新带文件锁，重复导入相同记录不会增加行数，已完成结果的关键字段冲突时拒绝覆盖。FAIL 表示延迟未达标，REVIEW 需复核，提前失败或数据不完整保留为 INCOMPLETE 或 INVALID。强制断电或 SIGKILL 后可手动补录。

```bash
cd /project
python3 src/vllm-ascend/script/debug/record_8k.py logs/novel-dev.*
```

手动导入只读原始目录，可指定多个目标或用 --dest 另选历史目录。只导入已结束的测量。可选 experiment.txt、devices.txt、sink_paths.txt 和 engine_times.txt 分别记录备注、实际卡号、历史版本的融合路径和引擎分段。不直接修改自动生成的表格。

## 逐块状态与 KV 写入

在项目容器内导出 PYTHONPATH=/project/runtime，事先在宿主机检查独占与空闲。probe_kv_store.py --device 0 比较三种写入的完整 BF16 位模式，--large 额外测试 16105 页上的普通调用和图回放，需约 3 GiB 空闲显存。probe_all_pages.py --device 0 对照四种通道数的 4K 单步、分块、双分叉、跨页 MTP 拒绝和图回放。这里的 0 指已核对的逻辑卡号。两个探针均在无服务时执行。

在前缀开关关闭、PREFIX_CACHING=1 MOME_MODE=all 的两次独立冷启动上分别运行 probe_internal_prefix.py --mode cold --out /project/logs/cold.jsonl 和 probe_internal_prefix.py --mode internal --out /project/logs/internal.jsonl --baseline /project/logs/cold.jsonl。可在第三次独立冷启动上使用 --mode boundary 作为等边界对照。--port 指定端口。internal 先发一个 4096 token 种子，再并发两个分叉，逐条核实 128、256、2048、3968 的命中和输出 ID。以上均为功能检查。

probe_prefix_replay.py --port 18082 --out /project/logs/独立文件名.jsonl 在同一个 all 服务中对每组使用独立 cache_salt。每个长度单独比较冷算、刚好到达边界后续算、4096 长前缀中间分叉，保存原文、token、命中和前五名 logprobs。共 4 组功能用例，每组含两次独立种子请求，不计入性能测试。任一命中或 token 异常退出非零。

## 异步与融合组合测量

run_8k.sh 接受显式同步或异步配置。组合实验使用项目分支内的融合代码和 /project/runtime。先核实服务日志和启动配置，再执行同一 dev 命令。记录融合路径、异步、KV 写入和实际推理版本。

在宿主机核对 4–7 卡全空闲、容器设备映射和健康状态。容器内使用与启动器一致的 CANN 自定义算子环境，ASCEND_VISIBLE_DEVICES=4,5,6,7 和 PYTHONPATH=/project/runtime，在 /project/src/vllm-ascend 下执行以下命令。

```bash
python3 -m pytest --noconftest --import-mode=importlib -q tests/ut/ops/test_openpangu_sink.py
python3 -u script/debug/probe_sink_ab.py
```

探针用固定种子生成输入，调用真实 SFA 后固定输出与统计量，仅计 sink 合并及 V 投影。对 12 和 24 头分别测 4、8、16、32 token 的图回放，按轮次交替顺序，记录每个形状的误差、耗时样本与中位数。算子计时不计入服务验收。随后使用同一份真实续写数据做完整服务对照。

## 同步解码回归清单

先在未占卡的 CPU 环境执行 `python3 script/debug/check_launcher.py` 和 `python3 -m pytest tests/ut/worker/test_openpangu_block_table.py`。本地复现与设备结果分开记录。

- 关闭日志的同版对照固定 TP4EP4、W4A8、128K、0.85、同步 MTP3、MNBT 4096、前缀 all、paired KV 和 sink。仅切换 PACK_BLOCK_TABLES。启动器不再启用图分发统计。需要隔离日志开销时，使用前一个保留统计的提交 d6cbdd7633，并显式保持相同块表开关。
- 短时 trace 检查满批 8 请求共 32 行，确认同形的 34 组块表只有一次提交。比较每步 CPU 调用和设备任务，不能把所有 H2D 都算入块表。缩批、只补 token 和只补请求分别检查 -1 槽位和 0 块号。回放边界覆盖 8→7→8、接受 0–3 枚、跨 128、前缀命中、抢占恢复。核对有效行、输出 ID 与主干和草稿回放。
- 性能验收单独停用采集，使用 16 条 8192 入、8192 出的真实续写，BS8 闭环，保留原文和接受率分段。均值 TTFT ≤ 1500 ms 且 TPOT ≤ 14 ms 才算达标。禁止将带栈结果作为性能基线。
