# OpenPangu 绑核与 Omni 算子复现

从 `debug/openpangu-mtp-nan` 的 vllm-ascend 仓库根目录执行。先跑 CPU 自检，再选择绑核或单卡算子。两组不要同时测。[交接记录](../OVERNIGHT.md)给出历史数据与判定口径。本目录没有自动启停服务、全局安装或模型默认替换。脚本按 Python 3.11+、Linux、Bash 编写。主机工具需要 Docker CLI、procfs 和设置本容器线程亲和性的权限。

## 1. 自检

只依赖 Python 标准库的绑核、恢复与时间轴测试可以单独运行。全套需要 PyTorch 和 requests。要校对原始 mHC 和自定义算子签名，请把两个变量设为下列可信源码仓的绝对路径。未设置时跳过 3 项上游对照，设备测试不会自动开启。

```bash
D="$PWD/script/debug/overnight"
python3 -B -m unittest discover -s "$D" -p 'affinity_live_test.py'
# VLLM_SRC 对应 vLLM 6f72ce41f7，OMNI_SRC 对应 omniai/omni-ops de01d9b
export VLLM_SRC OMNI_SRC
python3 -B -m unittest discover -s "$D" -p '*_test.py'
```

## 2. 绑核 A/B

适用场景为已获授权的独占离线 Docker 容器，网络模式 none，同步 TP4、EP4、MTP3、BS8、4096 批预算、目标与草稿 FULL。原异步 NaN 诊断服务没有同步主机标记。只做单独绑核与恢复可以跳过标记和压测，按[手动步骤](../OVERNIGHT.md)操作。工具拒绝重叠的 CPU 集合，核验容器、cgroup、进程标题、PID 与线程启动时间。新线程回退至所属主线程的原始掩码，恢复结果中会列出数量。宿主机要能识别带完整容器 ID 的 cgroup。

### 准备主机标记

以下仅在两个一次性调试副本执行，不能指向在线服务源码。先设 `VLLM_SRC` 和 `ASCEND_SRC`，分别为上述 vLLM 和本分支的干净副本。也可在已集成相同标记的同步基线上直接设置采集目录。补丁只加标记，不包含此前现场的 batchprep 和 metadata 实验变更。A、B 始终用同一配置，记录实际开关。脚本目录保留在当前仓库内。

```bash
set -eu
D="$PWD/script/debug/overnight"
: "${VLLM_SRC:?}" "${ASCEND_SRC:?}"
test ! -e "$VLLM_SRC/vllm/v1/openpangu_gap.py"
git -C "$VLLM_SRC" apply --check "$D/vllm.patch"
git -C "$ASCEND_SRC" apply --check "$D/ascend.patch"
cp -n "$D/openpangu_gap.py" "$VLLM_SRC/vllm/v1/"
git -C "$VLLM_SRC" apply "$D/vllm.patch"
git -C "$ASCEND_SRC" apply "$D/ascend.patch"
```

在独立同步服务进程启动前配置 `OPENPANGU_GAP_DIR` 为容器内可写空目录，挂给宿主机读取，预留至少 400 MiB。每个进程独立文件。另设 `VLLM_SERVER_DEV_MODE=1` 以提供复位前缀缓存的开发接口，严格限容器回环地址。核实加载的两仓路径及服务参数。撤销时停用调试副本，重新使用原始启动环境。不要在原服务中热换文件。

### 运行四轮

每轮使用 [accept_8k.py](../accept_8k.py) 校验过的同序 16 条 8192-token 输入，短测 1024 输出。需要容器里的 `vllm bench serve`、模型 tokenizer、`/prepared/{manifest.json,requests.jsonl,warmup.json}` 和可写结果目录。每轮预热前后均检查空闲并调用 reset_prefix_cache，要求成功。真实数据和模型不随仓库发布。raw 请求和生成文本只保存在隔离环境。基准关 profiler，设备采集另用新目录和开启 profiler 的专用实例。

按[现场复核](../OVERNIGHT.md)重新查出容器名称 C、宿主机 PID 和物理卡邻近 CPU。示例掩码只适用于交接时的 4–7 映射。宿主机运行以下命令，提前导出所列变量。容器内的脚本来自同一提交，RESULTS_HOST 是 AFFINITY_RESULTS 对应的宿主机路径，MARKS_HOST 是标记目录。服务名 openpangu-flash。

```bash
set -eu
D="$PWD/script/debug/overnight"
: "${C:?}" "${CORE:?}" "${TP0:?}" "${TP1:?}" "${TP2:?}" "${TP3:?}"
: "${PORT:?}" "${CONTAINER_REPO:?}" "${AFFINITY_RESULTS:?}" "${MARKS_HOST:?}" "${RESULTS_HOST:?}"
export PORT CONTAINER_REPO AFFINITY_RESULTS
export AFFINITY_PROFILE=0
# 如路径与默认值不同，另导出容器内的 MODEL_DIR 和 PREPARED
OUT="$PWD/affinity-$(date +%s)"
bash "$D/affinity_ab.sh" "$OUT" "$C" "$CORE" "$TP0" "$TP1" "$TP2" "$TP3" \
    28-31 4-15 16-27 68-79 80-91 -- bash "$D/affinity_client.sh"
python3 -B "$D/affinity_report.py" "$OUT" "$MARKS_HOST" "$RESULTS_HOST" > "$OUT/compare.json"
```

A1 原掩码 → B1 绑定 → B2 保持 → A2 恢复。每轮前后校验，比较 `compare.json` 中接受率、输出摘要差异条数、稳态步数、中位和 P95。正值表示 A 的主机耗时较长。时间范围互有重叠，不加总。若原进程已绑核，A 为实际初始掩码，不能叫作未绑核。脚本退出时会尝试还原。异常断电、SIGKILL 或权限失败后人工复核，确认当前服务与快照一致再执行以下命令。

```bash
python3 -B "$D/affinity_live.py" restore --state "$OUT/state.json"
python3 -B "$D/affinity_live.py" verify --state "$OUT/state.json" --expect original
```

如需逐步明细，单独执行以下命令。设备分析需要同一采集窗口的四份原始 kernel_details.csv，路径各自包含 `_rank0_` 至 `_rank3_`。设备端的未覆盖时间与主机代理指标分列。缺 rank、非匹配图、采集截断或零稳态步时先排查，不能算作零开销。

```bash
python3 -B "$D/affinity_host.py" "$MARKS_HOST" "$(cat "$OUT/A1.left")" "$(cat "$OUT/A1.right")" > "$OUT/A1-host.json"
python3 -B "$D/affinity_device.py" "$WINDOW"/*_rank[0-3]_*/*/kernel_details.csv > "$OUT/device.json"
```

## 3. Omni 独立算子

使用 [omni-ops](https://gitee.com/omniai/omni-ops) 的 `de01d9bec2bb345296da84443dd8d79b4793bced`。实测环境为 AArch64、910B4、CANN 9.2.1、Python 3.12、torch 2.10、torch_npu 2.10.0.post7、Triton Ascend，配套 vLLM Ascend 扩展与原 custom_transformer。已有可信的现场 runtime03 时直接复用，目录需含 pta、opp 和 manifest.sha256。只有编译阶段需要 Git 源码。没有二进制时，在与运行时 ABI 一致、已加载 CANN、具有驱动用户态库和编译依赖的隔离构建容器中执行。构建脚本使用完整五算子变体，耗时可能较长，现场微基准用的是按 key 精简构建。

```bash
D="$PWD/script/debug/overnight"
: "${OMNI_SRC:?本地 Git 仓}" "${OMNI_RUNTIME:?新目录的绝对路径}"
export OMNI_SRC OMNI_RUNTIME
# 若不使用镜像自带 JSON 头文件，导出 NLOHMANN_DIR，指向含 json.hpp 的目录
bash "$D/omni_build.sh"
```

在独立 NPU 容器中加载项目正常使用的 vLLM、vLLM Ascend、CANN 和 Triton 环境。将 OMNI_RUNTIME 指向构建结果，ASCEND_VENDOR 指向原 `custom_transformer` 目录。确认单独授权的物理卡映射到逻辑 0、没有并行负载，再显式启用。脚本不设置可见卡、不启动服务、不改全局库路径。运行时不需要模型权重。

```bash
set -eu
D="$PWD/script/debug/overnight"
: "${OMNI_RUNTIME:?}" "${ASCEND_VENDOR:?}"
export OMNI_RUNTIME ASCEND_VENDOR
bash "$D/omni_run.sh" check
export OMNI_LOGICAL_DEVICE=0
OUT=$(mktemp -d)
for mode in fia pioneer other_mhc other_conv; do
    bash "$D/omni_run.sh" "$mode" "$OUT/$mode.json" > "$OUT/$mode.log" 2>&1
done
echo "$OUT"
```

`check` 核对清单、原扩展和五个 Python 注册接口。运行失败检查日志与两套 vendor 的 op_api/lib。注意力默认校验本分支的 openpangu_sink.py 内容哈希。结果查看 device.checks 或 reports 以及 sweep.paired，核对数值再读配对时差。FIA 粗筛失败会退出 2。Pioneer 已预拼 K576，未包含转换和写入。mHC 比较 with_sinkhorn，卷积比较 separate。每一项只调用独立算子，未自动更改 TP4 的在线推理路径。
