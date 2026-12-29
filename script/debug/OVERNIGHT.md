# OpenPangu 2.0 Flash 夜间定位交接

[可执行工具、依赖和复现步骤](overnight/README.md)

2026-12-28 · TP4 / 910B4 · 交接时测试已暂停。优先回答 **四个 Worker 就近绑核、EngineCore 独立绑核后，每个稳定解码步能省多少主机时间，设备上的两段空档是否跟着缩短？** 第二项是定位异步 MTP 首次分叉。两项分开跑，不在同一组对照里替换算子。

## 现场和版本

- 交接时宿主机的隔离实例健康检查返回 200，物理 4–7 各有一个本项目 TP Worker，每卡 27078 MiB。此为交接快照，开始前重查，不复用旧 PID。保留服务，不动 0–3、别人的进程、宿主 IRQ 或内存页。尚未启动绑核 A/B。
- 当前为异步 `long-nans-01-r2`，带分段计数，六波已结束，marks 目录为空。这个实例可复核异步问题。比较同步开销需要按下面的同步配置单独准备，不能拿异步诊断的时延充当 A。先备好启动包和回退包，再由现场负责人在原容器切换，避免释放四卡。
- 现场工作目录由值班人员提供，调测脚本在 `scripts/debug/`，匿名结果在 `results/`。运行根目录下文记作 RUN。现场文件只在该机器可用，本文档分支不含整套实验挂载或编译产物。
- 服务器两仓 `debug/openpangu-sync-gap` 的 HEAD 为 vLLM `6f72ce41f7f300318ff1954b6c22c1d6effcc9a6`、vLLM Ascend `d5dd7cfb74318b1f22f8fdbf61021627756b8749`，另有工作区差异和容器只读挂载。本地 Ascend 实验树 `71e4619bbc`。交接分支 `debug/openpangu-mtp-nan` 只含说明和早期探针。每轮留存实际导入路径、差异和挂载文件哈希。

## 1. 先做绑核 A/B

此前同步叠加采集平均 77.677 ms/step，对照采集的 46 步平均 43.908 ms/step。差额 33.769 ms 中，任务表未覆盖多 14.452 ms，非通信任务并集多 14.103 ms，通信独占多 5.215 ms。两边采集和量化未完全对齐。未覆盖区间还可能含运行时、同步等待和采集盲区，不能全部归因于 Python。平均步长 3.08 时，45 ms/step 折算约 14.6 ms/token，仅用于量级核对。

### 现场复核

```bash
: "${C:?请指定本项目隔离容器名}"
: "${PORT:?请指定容器内服务端口}"
docker inspect -f '{{.Id}} {{.State.Running}} {{.HostConfig.NetworkMode}}' "$C"
docker top "$C" -eo pid,ppid,comm
docker exec "$C" curl -fsS --max-time 5 "http://127.0.0.1:${PORT}/health"
docker exec "$C" npu-smi info -m
npu-smi info -t topo
for i in 4 5 6 7; do npu-smi info -i "$i" -t proc-mem; done
for n in /sys/devices/system/node/node*; do echo "$n"; cat "$n/cpulist"; done
# 只读核对当前容器的五个进程，按线程汇总
for p in $(docker top "$C" -eo pid,comm | awk '$2 ~ /^VLLM::(EngineCor|Worker_TP)/ {print $1}'); do
  echo "$p"
  grep -h '^Cpus_allowed_list:' /proc/"$p"/task/*/status | sort | uniq -c
done
```

21:19:55 观察到四个 Worker 均报 Bind cpus failed，实际 219、216、217、216 个线程和 EngineCore 的 27 个线程均为 0–255。容器逻辑 0–3 对应物理 4–7。Ascend `vllm_ascend/cpu_binding.py` L87-L100、L131-L201、L553-L577 中进程使用逻辑号，拓扑表仍以物理号索引。先按单芯片映射将拓扑键转为逻辑号，再取进程允许集合交集，检查缺键和重复。相同编号机器须保持原结果。`vllm_ascend/worker/worker.py` L961-L971 捕获失败后继续运行。不要直接调用包含迁页或 IRQ 操作的整套绑定入口。

| 角色 | 逻辑卡 | 物理卡 | 实测邻近 CPU | B 建议起点 |
| --- | --- | --- | --- | --- |
| Worker TP0 | 0 | 4 | 0–31 | 4–15 |
| Worker TP1 | 1 | 5 | 0–31 | 16–27 |
| Worker TP2 | 2 | 6 | 64–95 | 68–79 |
| Worker TP3 | 3 | 7 | 64–95 | 80–91 |
| EngineCore | 无 | 无 | 单列 | 28–31 |

这些是候选掩码，未实测收益。先排除繁忙核、已有独占核和容器禁止使用的核。五组不重叠，API Server 保持不变。按卡上实际 PID、父进程、容器 cgroup 和启动时刻确认身份。先快照所有线程，再绑定并重读每个 TID，测后再次核对。不要只设主线程。

### 最小可复验流程

1. 复用 RUN 下 `combo-both/argv.json` 和 `batchprep-overlay` 对照。单机 TP4、EP4、W4A8、MTP3、同步、目标和草稿 FULL、BS8、128K 上限、4096 批预算，paired KV、Sink 融合、all、满批表合并、目标 metadata 复用、批量位置准备均保持一致。记录 HCCL 和 LCCL 确定性开关以及 torch 实际状态。先验证标记文件有 core 和四个 rank，上一轮异步启动脚本没有设置 `OPENPANGU_GAP_DIR`。
2. 用同一服务做 A1 → B1 → B2 → A2。A 为实际未绑，B 同时绑 Worker 和 EngineCore。时间充足再加仅 Worker 组。每轮开始时清空在途请求，复位前缀缓存，核对实际命中为零。复位不可用就使用经验证的独立 cache salt 或同配置冷启。保持提示内容、顺序和预热一致。
3. 使用 `/prepared` 已校验的前 16 条真实 8192-token 输入，短测每条生成 1024。参考服务器 `script/debug/overnight/gap_bench.py` L40-L137 的 `vllm bench serve` 参数，固定 `--request-rate inf --max-concurrency 8 --num-prompts 16 --disable-shuffle --temperature 0 --ignore-eos`。先做无 profiler 的主机标记对照，另开同配置采集窗口对齐设备。分支脚本按轮创建目录，仅在 AFFINITY_PROFILE=1 时启用采集。不得覆盖原数据。
4. 仅保留前后相邻步也为 8 请求、32 个真实查询行的纯解码。排除补位预填、缩批、尾部 padding、首次捕图和采集启停。每轮先核对 16 个成功、131072 输入、16384 输出、0 抢占、0 命中。报告每个 rank 的步数和剔除原因。设备样本少时增加独立窗口，不能把同一步的四个 rank 当四个独立样本。
5. 异常或结束时按原快照还原每线程掩码，核查新线程与已退出线程，保留服务。现场已有 `script/debug/overnight/affinity_live.py`，仅经过 CPU 模拟，尚未在服务上应用。以下命令中的 PID 必须来自当次核验，在本仓根目录执行，每次快照使用新文件。

```bash
mkdir -p "$PWD/results"
STATE="$PWD/results/affinity-$(date +%s).json"
TOOL=script/debug/overnight/affinity_live.py
python3 -B "$TOOL" snapshot --container "$C" --pids "$CORE" "$TP0" "$TP1" "$TP2" "$TP3" --cpus 28-31 4-15 16-27 68-79 80-91 --state "$STATE"
python3 -B "$TOOL" verify --expect original --state "$STATE"
# 跑 A1，检查成功后才进入下一段
python3 -B "$TOOL" apply --state "$STATE"
python3 -B "$TOOL" verify --expect bound --state "$STATE"
# 跑 B1、B2，逐轮复核。中断也执行还原
python3 -B "$TOOL" restore --state "$STATE"
python3 -B "$TOOL" verify --expect original --state "$STATE"
# 跑 A2
```

### 要交回的表

| 每步指标，ms | A1 中位/P95 | B1 | B2 | A2 | A 减 B |
| --- | --- | --- | --- | --- | --- |
| EngineCore schedule / update | | | | | |
| Worker inputs / metadata / event.wait | | | | | |
| Pack 结束到 Fill 开始 | | | | | |
| Index 结束到 Clip 开始 | | | | | |
| Target→Draft / Draft→Target 未覆盖 | | | | | |
| 整步 | | | | | |

- 主机按单调时钟，vLLM `vllm/v1/engine/core.py` L601-L641 记录 schedule、发出执行、采样、更新和草稿交接。Ascend `vllm_ascend/worker/model_runner_v1.py` L1443-L1472、L1848-L1851、L2522 附近、L3533-L3535 区分输入、索引、metadata、clamp。以上为带标记实验树行号。vLLM `vllm/v1/worker/gpu_model_runner.py` L4952-L4954 的 event.wait 是等待。嵌套范围不可相加。
- 设备用原始 CSV 微秒小数精确换算时间。按目标图 92 个 HcPre 划步，确认 Pack 输出 8×3，取其后首个 Fill(1)，再取最后一个 Index(24) 到 ClipByValueV2(32)。区分跨度和扣除所有流任务并集后的未覆盖时间。主机 event.wait.end→下一 Fill 及 index.end→clamp.begin 只能做代理，用时间轴相交判定重叠。
- 同时报告每轮接受数/提出数、实际输出步长、输出摘要差异条数与首差位置、TTFT、TPOT、HBM。若 A1 与 A2 漂移大于组间差、实际掩码不符或输出与接受率变化，不把 TPOT 差额归因于绑核。两个方向均缩短且整步随之下降才列为收益。最终 8192→8192 另验。

## 2. 异步 MTP 先定位首个不同的有效行

短请求曾观察到草稿 FULL 捕获时打包卷积权重全零。权重加载后、首桶捕获前预建卷积和注意力两类常量后，短例接受 715/2649，eager 参照 722/2628，25 条文本摘要一致。长例 FULL 和 eager 各自重复仍分叉，不能从这里断定关闭草稿图可以修复。具体取样点见 [首层探针](MTP_NAN.md)。

最新六波 HTTP 均为 200。rank 0 Target 共 246 步、3006 行，未检出 NaN。第 39、81、161 步在客户端窗口外，报告 `results/deck02-nan2.json` 为 exit 2。未覆盖 Draft 和其他 rank。原始 NaN 计数按请求下标取行，MTP 应按每请求 1 + 实际草稿数分段，单列 padding 和丢弃行。零告警不能排除精度问题。

1. 固定权重、采样、图桶、缓存状态和请求顺序，先比较重复运行的首差 token，再按请求、rank、步号、有效行回溯。记录首差前 top1/top2 间距、数值是否有限、各层误差和首个差异算子。不要外发原始 token 或提示。
2. 检查上步采样、草稿、有效数到本步输入的交接。Ascend `vllm_ascend/worker/model_runner_v1.py` L1343-L1353、L1462-L1463、L1512-L1532、L1769-L1844 与 `vllm_ascend/spec_decode/utils.py` L61-L86。固定副本对照同请求的旧行、目标位置、槽位与回滚，按逻辑请求对齐异步尾部。探针增加同步，另做无探针对照。
3. 若交接一致，检查相同逻辑页更换物理页时首差是否随布局移动。预置 `long-handoff-01`、`long-pages-01` 尚未实机验证，先做前者。只在专用隔离实例、请求已清空且页池空闲条件成立时做页序干预。若首枚已分叉，优先查预填最后一行和前一请求残留。

## 3. Omni 算子候选单独验证

公开 [omniai/omni-ops](https://gitee.com/omniai/omni-ops/blob/master/README.md) `de01d9b` 已在 910B4 物理卡 4 的独立进程实测。CANN 9.2.1、Torch 2.10、torch_npu 2.10.0.post7，合成 BF16、32 行、单卡图回放。短图和长图总时差除以新增调用数，再取 16 轮配对差的中位数。单次回放约 300 µs，不能直接当单算子时间。

| 路径 | 原版 → 候选 µs/次 | 判读 |
| --- | --- | --- |
| SWA512 FIA Sink | 214.61 → 144.69 | 含按层 metadata 和 V，16/16 轮更快，最大相对 L2 约 0.314% |
| DSA Pioneer 12 头 | 260.87 → 186.52 | 含 Q 拼接和 V，预置 K576，未计缓存改造，最大相对 L2 约 0.341% |
| Mega mHC 加 20 轮 Sinkhorn | 77.34 → 39.21，无中间 RMS。83.37 → 57.30，有中间 RMS | 两种配置均有数值差，裸输出还需归一化 |
| 五行卷积加独立残差 | 三种宽度均无稳定收益 | 稳态输出与历史一致，融合残差会改变舍入。五行历史不能直接复用六行环形页 |

原始摘要在 `results/omni-{fia01,pioneer01,mhc01,conv02}.json`。优先试 SWA512 单一路径，保留预填、缩批、草稿和不匹配布局回退，验证跨页、换行、回滚、图地址与接受率。其次验证 mHC，再评估 Pioneer 的 K576 写入和 128K 容量。上述数字均为独立微基准，未替换常驻服务，不能相加作为整模收益。请返回实际分支、可复算统计、失败样本摘要和下一处最早差异。
