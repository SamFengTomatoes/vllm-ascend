# 四卡启动与停止

## 环境

在已配置的 910B4 Linux 宿主机执行。需要 Bash、timeout、npu-smi、Git、Docker，以及运行中的 vLLM Ascend 0.30.0 容器。容器内需要 bash、ps、Python、torch_npu、CANN 和镜像提供的 custom_transformer 算子库。模型仅监听容器内 127.0.0.1，服务名 openpangu-flash。仅加载已核验的权重和 tokenizer，启动参数包含 --trust-remote-code。

将项目根挂载到容器 /project。src/vllm 和 src/vllm-ascend 应同为 proj/openpangu2-flash-910b4 或同为 feat/openpangu-omniinfer，开启下述任一 OmniInfer 实验时必须同为后者，容器 /project/runtime 应能导入这两个工作树的 Python 源码和匹配的二进制。基线 vLLM 09cbd19d21，Ascend 082aeda5a7。模型目录需包含 model.safetensors.index.json 和 quant_model_description.json。

## 启动

```bash
export PROJECT_DIR=/kvcachepool/part1/openpangu2-flash-910b4
cd "$PROJECT_DIR"
export CONTAINER=openpangu2-flash-910b4-dev CARDS=4,5,6,7
export TP=4 PROFILE=mtp MAX_LEN=131072 BATCH_TOKENS=4096 PORT=18082
launcher=src/vllm-ascend/script/serve/openpangu.sh
bash "$launcher" config
bash "$launcher" start
for i in $(seq 1 90); do
    if bash "$launcher" health 2>/dev/null; then break; fi
    sleep 5
done
bash "$launcher" health && docker exec "$CONTAINER" curl -fsS \
  "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
  -d '{"model":"openpangu-flash","prompt":[148899,33949,4223,5744],"add_special_tokens":false,"temperature":0,"max_tokens":8}'
```

start 仅提交启动请求。health 核实 PID、/health 与 /v1/models，预期输出 openpangu-flash ready。生成应返回 HTTP 200 和 choices。首个多 token 请求之后核查本次启动日志中的 Chunked prefill、FULL_DECODE_ONLY、Graph capturing finished。默认关闭图分发统计和 OpenPangu 回放通知。建图成功只证明捕获完成，实际回放需另看设备 trace。固定归约，异步调度默认关闭。前缀缓存默认关闭。

| 参数 | 默认值与范围 |
|---|---|
| PROJECT_DIR | 上述宿主机目录，须与 Docker 的 /project 挂载相符 |
| CONTAINER | openpangu2-flash-910b4-dev，运行中的项目容器 |
| CARDS | 4,5,6,7。四个独立物理编号，必须与实际设备节点一致 |
| MODEL | /project/weights/openPangu-2.0-Flash-W4A8-ssz，可切换为 /project/weights 下的已验证同格式目录 |
| PROFILE | mtp 为三层草稿、128 token 页、FULL_DECODE_ONLY。graph 为无投机解码图。hc 为融合 mHC 的 eager 对照。reference 为 eager 参考。trace 额外启用逐层调试钩子 |
| PREFIX_CACHING | 0 默认关闭，1 仅用于 graph 或 mtp 的前缀实验。显式返回 prompt_tokens_details.cached_tokens。要求两个项目分支同步至包含环形页复制支持的版本，禁止混用旧版后端。见[短测](../debug/README.md#align) |
| TP | 4 或 2，DP 自动取 4/TP，EP4 |
| MOME_MODE | align 默认保留调度步尾状态。PREFIX_CACHING=1 MOME_MODE=all 使用逐块快照，必须同步 vLLM 项目分支，核对日志中块长 128、容量和实际命中 |
| ASYNC_SCHEDULING | 0 同步（默认），1 显式请求异步调度，检查引擎日志确认 |
| SINK_FUSION | 0 关闭（默认），1 使用同一工作树中的 MTP Decode Sink 融合，实际路径在单独采集的设备 trace 中核验 |
| OMNI_FIA | 0 默认关闭，1 在主干 SWA512 满规格图上尝试 FIA Sink，要求 128K、页长 128、32 个图内 token、12 个本地头 |
| SHARE_FIA_TILING | 0 默认关闭，1 允许同一次 Decode 前向中、同一流上、长度来源相同的 SWA512 层共享 FIA 元数据。必须同时设 OMNI_FIA=1，否则启动器退出码为 2 |
| OMNI_PREFILL_FIA | 0 默认关闭，1 在符合条件的 SWA512 分块预填中尝试 FIA Sink。可独立开启，不会启用 Decode FIA |
| OMNI_MHC | 0 默认关闭，1 尝试同层 Mega mHC 与 20 轮 Sinkhorn，保留原有 mHC 开关 |
| SHARE_PREFILL_ROPE | 0 默认关闭，1 在同一次纯预填前向中复用 RoPE 行，无需 Omni 算子包 |
| OMNI_ROOT | 默认空，沿用容器中已配置的依赖。启用 OMNI_FIA、OMNI_PREFILL_FIA 或 OMNI_MHC 时可设为容器内的 runtime03 绝对路径，不含冒号或上级目录分量 |
| KV_STORE | paired 对真实预填同时写 latent 和 RoPE，legacy 使用逐平面写入。图回放始终使用旧路径 |
| BATCH_TOKENS | mtp 和 graph 双拓扑默认 4096，可传 2048 或 512。其余配置传 512。reference、trace 实际使用 256、2 个请求，其他模式最多 8 个请求 |
| MAX_LEN | 131072，单请求输入输出合计上限，可设 256 至 131072 |
| PORT | 18082，可设 1000 至 65535 |
| PACK_BLOCK_TABLES | 1 默认允许同步 mtp 满批合并提交同形块表，0 保留逐组提交。非满批、异步、DCP、异形表、环形表保持逐组提交。空 padding 保护独立生效 |
| PROFILE_STACK | 0 默认关闭，1 需 NPUPROFILE=1，传 torch_profiler_with_stack=true。当前 Ascend 后端映射到 with_modules，需检查实际 Python 帧。不用于时延验收 |
| NPUPROFILE | 0 关闭。1 打开采集接口，延迟 2 步，采集 3 步。调测入口自动设为 1 |

verify_cards.py 无位置参数，由启动器传入 ASCEND_VISIBLE_DEVICES 核验物理与逻辑编号。启动前两次检查卡进程。有占用请等待，保持显存比例 0.85，不干预其他任务。切换 TP2 时指定 TP=2。

## 运维与排查

```bash
tail -n 60 "logs/openpangu-$PORT.log"
bash "$launcher" restart
# 重新检查 health，确认请求已结束后停止
bash "$launcher" stop
```

日志追加至 logs/openpangu-$PORT.log，PID 位于 logs/openpangu-$PORT.pid。按本次 PID 和时间范围读取。stop 根据模型、端口和 PID 校验后发送 SIGINT。restart 顺序执行停止和启动。已退出的实例使用 start。管理命令使用同一组环境变量，避免同时操作同一端口。若检查失败，依次核对分支、容器挂载、四卡进程、模型文件、运行时导入和端口。服务启动后显存不足时复查初始化期间是否有其他进程进入。调测和正式实例共用端口与 PID，不能并行。

## TP4 组合实验

沿用上面的项目、容器和卡号。在 start 前设置以下参数，先运行 config 核对。启动参数应包含 paired、sink 和同步调度。成功路径不再打印调测日志，独立采集时检查 ScatterPaKvCache 和两个 sink 核。冷算和复用差异仍需核查。

```bash
export PROFILE=mtp TP=4 SINK_FUSION=1 ASYNC_SCHEDULING=0 KV_STORE=paired PACK_BLOCK_TABLES=1
export PREFIX_CACHING=1 MOME_MODE=all BATCH_TOKENS=4096
bash src/vllm-ascend/script/serve/openpangu.sh config
```

## OmniInfer 分支实验

五个实验开关均要求 PROFILE=mtp、TP=4，沿用三枚草稿、四卡和原有调度设置。下例先在同一分支预览全关基线，再预览单独启用预填 FIA、逐层 Decode FIA 和共享元数据三套参数。后两组仅改变共享开关。config 仅显示 vLLM 命令，不访问容器或验证文件。

```bash
export PROFILE=mtp TP=4 MAX_LEN=131072 BATCH_TOKENS=4096 ASYNC_SCHEDULING=0
export OMNI_ROOT=/project/runtime03  # 按容器内已挂载的实际位置修改
export OMNI_FIA=0 SHARE_FIA_TILING=0 OMNI_PREFILL_FIA=0 OMNI_MHC=0 SHARE_PREFILL_ROPE=0
bash "$launcher" config
OMNI_PREFILL_FIA=1 bash "$launcher" config
OMNI_FIA=1 bash "$launcher" config
OMNI_FIA=1 SHARE_FIA_TILING=1 bash "$launcher" config
```

确认分支和卡空闲后沿用前述 start、health 流程。若提供 OMNI_ROOT，启动和重启前检查 `pta/omni_custom_ops` 以及 `opp/vendors/omni_custom_transformer/op_api/lib/libcust_opapi.so`。先保留镜像 custom_transformer，再加入 Omni 的 OPP 和 op_api/lib。PTA 路径只对服务进程及其子进程生效。不会自动下载或安装。运行时必须与设备、CANN、torch_npu 和算子变体匹配。

检查日志中的 unavailable 警告，在独立采集里核实实际调用。缺少可选扩展或形状不符时可能走原路径，不能凭预览参数判定命中。共享实验只覆盖本次前向，不能跨步复用，也不能仅凭窗口相同就共享。预填实验需匹配 runtime03 的 TND 分页内核。

910B4 单卡合成输入上，30 层共享原型与逐层 FIA 的输出逐位一致，未计 V 投影。Decode FIA 自身与原路径已有差异，32 个有效 token 的一组输出相对 L2 误差约 0.315%。分块预填原型在边界、首块、续块和不等长批次上的输出相对 L2 误差为 0.305% 至 0.319%，最大单行约 0.380%。整模仍需对照首字 logits、生成 token、MTP 接受率、TTFT 和 TPOT。

回退共享时只设 `SHARE_FIA_TILING=0`，保留逐层 Decode FIA。完整回退时设置 `OMNI_FIA=0 SHARE_FIA_TILING=0 OMNI_PREFILL_FIA=0 OMNI_MHC=0 SHARE_PREFILL_ROPE=0` 后按原重启流程重建图。两个 FIA 开关与 OMNI_MHC 均关闭时忽略 OMNI_ROOT。
