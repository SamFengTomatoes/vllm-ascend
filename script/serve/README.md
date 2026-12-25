# 四卡启动与停止

## 环境

在已配置的 910B4 Linux 宿主机执行。需要 Bash、timeout、npu-smi、Git、Docker，以及运行中的 vLLM Ascend 0.30.0 容器。容器内需要 bash、ps、Python、torch_npu、CANN 和镜像提供的 custom_transformer 算子库。模型仅监听容器内 127.0.0.1，服务名 openpangu-flash。仅加载已核验的权重和 tokenizer，启动参数包含 --trust-remote-code。

将项目根挂载到容器 /project。src/vllm 和 src/vllm-ascend 都应切到 proj/openpangu2-flash-910b4，容器 /project/runtime 应能导入这两个工作树的 Python 源码和匹配的二进制。基线 vLLM 09cbd19d21，Ascend 082aeda5a7。模型目录需包含 model.safetensors.index.json 和 quant_model_description.json。

## 启动

```bash
export PROJECT_DIR=/kvcachepool/part1/openpangu2-flash-910b4
cd "$PROJECT_DIR"
export CONTAINER=openpangu2-flash-910b4-dev CARDS=4,5,6,7
export TP=4 PROFILE=mtp MAX_LEN=131072 BATCH_TOKENS=2048 PORT=18082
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

start 仅提交启动请求。health 核实 PID、/health 与 /v1/models，预期输出 openpangu-flash ready。生成应返回 HTTP 200 和 choices。首个多 token 请求之后核查本次启动日志中的 Chunked prefill、FULL_DECODE_ONLY、Graph capturing finished 和 ACL graph replay is active。固定归约，异步调度关闭。前缀缓存默认关闭。

| 参数 | 默认值与范围 |
|---|---|
| PROJECT_DIR | 上述宿主机目录，须与 Docker 的 /project 挂载相符 |
| CONTAINER | openpangu2-flash-910b4-dev，运行中的项目容器 |
| CARDS | 4,5,6,7。四个独立物理编号，必须与实际设备节点一致 |
| MODEL | /project/weights/openPangu-2.0-Flash-W4A8-ssz，可切换为 /project/weights 下的已验证同格式目录 |
| PROFILE | mtp 为三层草稿、128 token 页、FULL_DECODE_ONLY。graph 为无投机解码图。hc 为融合 mHC 的 eager 对照。reference 为 eager 参考。trace 额外启用逐层调试钩子 |
| PREFIX_CACHING | 0 默认关闭，1 仅用于 graph 或 mtp 的 align 实验。显式返回 prompt_tokens_details.cached_tokens。要求两个项目分支同步至包含环形页复制支持的版本，禁止混用旧版后端。见[短测](../debug/README.md#align) |
| TP | 4 或 2，DP 自动取 4/TP，EP4 |
| BATCH_TOKENS | TP4 mtp 默认 2048，也可选 512。其余配置传 512。reference、trace 实际使用 256、2 个请求，其他模式最多 8 个请求 |
| MAX_LEN | 131072，单请求输入输出合计上限，可设 256 至 131072 |
| PORT | 18082，可设 1000 至 65535 |
| NPUPROFILE | 0 关闭。1 打开采集接口，延迟 2 步，采集 3 步。调测入口自动设为 1 |

verify_cards.py 无位置参数，由启动器传入 ASCEND_VISIBLE_DEVICES 核验物理与逻辑编号。启动前两次检查卡进程。有占用请等待，保持显存比例 0.85，不干预其他任务。切换 TP2 时同时指定 TP=2 BATCH_TOKENS=512。

## 运维与排查

```bash
tail -n 60 "logs/openpangu-$PORT.log"
bash "$launcher" restart
# 重新检查 health，确认请求已结束后停止
bash "$launcher" stop
```

日志追加至 logs/openpangu-$PORT.log，PID 位于 logs/openpangu-$PORT.pid。按本次 PID 和时间范围读取。stop 根据模型、端口和 PID 校验后发送 SIGINT。restart 顺序执行停止和启动。已退出的实例使用 start。管理命令使用同一组环境变量，避免同时操作同一端口。若检查失败，依次核对分支、容器挂载、四卡进程、模型文件、运行时导入和端口。服务启动后显存不足时复查初始化期间是否有其他进程进入。调测和正式实例共用端口与 PID，不能并行。

## sink 融合对照

仅在 proj/openpangu2-flash-910b4-sink-ab 实验分支使用。宿主机项目目录保留主分支 src/vllm-ascend，另把本分支检出至 src/vllm-ascend-sink-ab。容器 /project/runtime-sink-ab/vllm_ascend 下 Python 源码链接指向实验工作树，二进制依赖与 /project/runtime 一致。SINK_FUSION 默认 0 使用原运行时，设为 1 仅支持 PROFILE=mtp，切换至独立运行时并启用 decode sink 融合。其余参数、停止、重启、日志和资源检查同上。

```bash
cd /kvcachepool/part1/openpangu2-flash-910b4
export PROFILE=mtp TP=4 PREFIX_CACHING=0 SINK_FUSION=1
script=src/vllm-ascend-sink-ab/script/serve/openpangu.sh
bash "$script" config
bash "$script" start
bash "$script" health
# 测试结束后执行 bash "$script" stop
```

先确认原路径、候选路径的输出与图回放，通过后分别重启使用相同的 8K 续写请求。任何精度异常或图回放失败均停用候选，停止本次服务后设 SINK_FUSION=0 重启。
