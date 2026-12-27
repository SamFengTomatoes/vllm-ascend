# openPangu 异步 MTP 首层 NaN 排查

目标是在同一次草稿预填中，找出第一处从有限值变为 NaN 或 Inf 的元素，再确认它是否落在实际采样行。分支 `debug/openpangu-mtp-nan` 只提供[独立探针](probe_mtp_boundary.py)、测试和说明。拉取分支不会自动插桩，不改变推理结果。需要在内网调试副本接入下方片段。

| 仓库 | 对照版本 | 取样位置 |
| --- | --- | --- |
| vLLM | `6f72ce41f7f300318ff1954b6c22c1d6effcc9a6` | `vllm/model_executor/models/openpangu_v2.py` L446-L451，分页注意力的外层卷积返回和输出投影 |
| vLLM Ascend | `d5dd7cfb74318b1f22f8fdbf61021627756b8749` | `vllm_ascend/spec_decode/step3p5.py` L530-L552，首层隐藏态和第一枚草稿的采样行 |

## 1. 先核对版本与取样点

据内网观察，部分请求在预填首个草稿层就出现非有限值，随后草稿全零，接受率为零。非有限值在本地投影前已被发现，跨卡求和会扩大影响。设备同步、拷贝流合并、逐个关闭定制算子及打包块表的尝试均未消除问题。以下实验尚未在故障环境验证。

在调试分支根目录用 CPU 自检，依赖 PyTorch，单测另需 pytest。记录两仓的分支、完整 SHA、工作区差异，以及 worker 实际导入的文件路径。内网若有改动，按函数定位。

```bash
git branch --show-current
git rev-parse HEAD
git status --short
python3 script/debug/probe_mtp_boundary.py
python3 -m pytest --noconftest -q tests/ut/ops/test_openpangu_mtp_boundary.py
```

预期看到五组 OK 和 12 passed。自检只验证探针，不能证明 NPU 的 pad 实现或异步时序。将本分支的 `script/debug` 绝对路径加入调试 worker 的 Python 模块搜索路径，确认每个 worker 都能导入 `probe_mtp_boundary`。例如在容器内的本仓根目录、启动进程前执行以下命令。

```bash
export PYTHONPATH="$PWD/script/debug${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import probe_mtp_boundary as p; print(p.__file__)'
```

**先区分底层卷积和外层返回值。** 本仓 `vllm_ascend/ops/openpangu_mome.py` L55-L69 在 causal_conv1d_fn 返回 filtered 后还要执行 x + filtered。vLLM `vllm/model_executor/models/openpangu_v2.py` L363-L378、L446-L451 根据输入行数与 count 的差计算 pad，随后无条件调用 F.pad。若内网已经旁路这一步，先记录实际调用，避免为了取样把它加回来。

```mermaid
flowchart LR
    X[attended] --> K[短卷积]
    K -->|filtered| R[残差加法]
    X --> R
    R --> A[A 外层 out]
    A --> P[F.pad]
    P -.复读 out.-> B[B 原张量]
    P --> C[C 填充结果]
    C --> D[D 投影 pre-hook]
    D --> E[本地投影]
    E --> F[跨卡求和]
```

## 2. 第一轮只切换投影输入

固定同一组请求、并发和到达顺序、预填分块、异步调度、MTP3、TP、图配置、算子开关和采样参数。先保留原版记录故障数和总请求数。各轮使用相同预热，按实际 pad 分桶。只改首个预测层的 eager 预填。记录 step、rank、层前缀、行数、请求行范围、实际采样行和最早异常步，区分纯预填与混合批。

在 vLLM 临时调试副本的 `FlashMLA.forward` 中保留 L450 的 `out = conv(2, self.o_conv, attended)`，用下段替代紧随其后的 L451。模型文件原有 F 和 CUDAGraphMode 导入可复用。第一个预测层编号来自 vLLM `vllm/model_executor/models/openpangu_v2_mtp.py` L59-L71、L80-L83。先确认实际前缀，本模型为第 46 层。

```python
# 放在模块导入区
from probe_mtp_boundary import BoundaryProbe, projection_input

# 以下放在 out = conv(2, self.o_conv, attended) 之后
target = (
    context.cudagraph_runtime_mode == CUDAGraphMode.NONE
    and self.prefix.endswith(".layers.46.self_attn")
    and m.num_prefills > 0
)
if target:
    return self.o_proj(projection_input(out, pad, mode="pad"))[0]
return self.o_proj(F.pad(out, (0, 0, 0, pad)))[0]
```

| mode | pad 为零时的实参 | 判读 |
| --- | --- | --- |
| `pad` | 原 F.pad | 对照组，与未插桩基准比复现率 |
| `direct` | out | 同址直传，排除这次 pad 调用 |
| `clone` | out.clone() | 保留一次显式复制，和前两组比较 |

非零 pad 时三种模式均保持原逻辑，包括裁剪。仅 pad 组坏，优先查填充路径。pad 和 clone 组都坏、直传组好，优先查复制、分配和时序。三组都坏，直接做四点取样。任何单轮未复现都不能证明修复，尤其要检查目标条件是否实际命中。

## 3. 第二轮只对目标步做四点快照

每个 rank 独立使用一个 BoundaryProbe。只在 eager 路径执行，避开图捕获和回放。建议先在外部按请求或调度步选中目标批。下面是最小接线示例，复用上一节的 target，替换上一节的 if target 和末行 return。它会采集每个匹配批，首次排查可用，输出到 worker 日志。若已知道故障步，在 target 中额外限定那一步。

```python
# 模块导入区另加 import json 和 import torch.distributed as dist
if target:
    mode = "pad"
    probe = BoundaryProbe(out.device, max(len(out), len(out) + pad), out.shape[1])
    result = probe.project(self.o_proj, out, pad, mode)
    record = probe.report()
    record.update(rank=dist.get_rank(), layer=self.prefix, mode=mode, count=count,
                  ends=list(m.actual_seq_lengths_q))
    print("MTP_BOUNDARY", json.dumps(record), flush=True)
    return result[0]
return self.o_proj(F.pad(out, (0, 0, 0, pad)))[0]
```

上例覆盖本地基线的 F.pad 路径。若实际代码已直传且 pad 为零，用 direct 保持现场。若使用其他转换，按原顺序分别调用 start(out, pad)、after_pad(out, actual_input)，再给 o_proj 临时注册 before_proj，参考探针的 project 方法，确保 finally 移除 hook。

- 四次 `copy_` 排在当前流上，report 才回传 CPU，按 BF16 原始位检查。快照额外占用约 8 × max_rows × channels 字节每卡。保留原对象会延长存储生命周期，report 会产生主机等待。若故障消失，可在目标步前预分配一次，前向结束后再读报告，或退回第一轮。每个实例只采一次。
- 例子中没有采样行，所以 bad_sample_rows 为空。实际下标可从本仓 `vllm_ascend/spec_decode/step3p5.py` L537-L552 对齐，取有效请求对应的 token_indices_to_sample，排除 LM head 填充。拿得到时调用 `probe.report(sample_rows)`，传入 Python 整数列表。异步拒绝时下标可能早于请求末行，见 `vllm_ascend/spec_decode/llm_base_proposer.py` L2429-L2441。
- 将日志与内网已有的 step、请求标识、位置和流记录关联，逐 rank 比较同一步。不要跨进程比较地址。按第一处异常的行列回看四份数据，不能仅凭整张量的有限值比例判断。

| 字段 | 含义 |
| --- | --- |
| data、storage、offset、shape、stride | 当前对象首地址、存储基址、元素偏移和布局。四处均要求 BF16 |
| nonfinite_common、nonfinite_tail | 四份数据共有行及额外尾行的非有限元素数。裁剪时原张量也可能有尾行 |
| first_bad、bad_sample_rows | 首个非有限元素的行、列和十六进制位值，以及传入的采样行中受影响的行 |
| changed_common、first_change | 与前一取样点的共有行逐位差异数，首处差异的行、列、旧值和新值 |
| changed_since_pad | D 对 C 的全量差异数，形状不同时为 null |

## 4. 看到首个异常后怎么走

| 现场 | 下一步 |
| --- | --- |
| A 已坏 | 对同一坐标比 attended、filtered、残差加法，检查两行历史是否正确 |
| A 好、B 坏 | 原 out 复读变值。核实同址同布局，查未完成写入、跨流依赖、越界写及探针扰动 |
| A/B 好、C 坏 | 先分清共有行和补行，再对照三种 mode，检查目标缓冲的写入与复用 |
| C 好、D 坏 | 核对 pre-hook 顺序、包装器、实际实参和第一处差异，确认有无其他写入者 |
| 仅无效行坏 | 追踪是否进入有效采样行或影响后续状态，不能据此认定请求已坏 |
| A 到 D 都好但同一次仍全零 | 比本地投影输出、归约前后、采样行 logits、生成的草稿 ID 和验收实际消费的 ID |

**请求边界只在尚未逐项核对时补查。** 本仓 `vllm_ascend/spec_decode/step3p5.py` L447-L452 已复制设备边界，`vllm_ascend/attention/attention_v1.py` L361-L365、L408-L420 又从 CPU 非阻塞复制，保留两份字段。vLLM `vllm/model_executor/models/openpangu_v2.py` L370-L377 实际取 query_start_loc。对照提交时独立保存的 CPU 值、故障步 m.query_start_loc 与 m.query_start_loc_gpu 的每个元素。若三者一致，降低此方向优先级。仅凭二次复制无法证明发生竞争。

**再跟两步第一枚草稿。** 本仓 `vllm_ascend/ops/triton/openpangu_mome.py` L106-L138、L198-L216 保存卷积原始输入，`vllm_ascend/ops/openpangu_paged.py` L219-L234 在输出投影前已写本层 KV。`vllm_ascend/spec_decode/step3p5.py` L584-L586、L633-L669 将隐藏态传给同轮下一层。首层投影输入坏能影响同轮后两枚，后续每轮首枚持续为零还需解释。分别核对预填末步和接着两个 decode 步的首层入口、状态读回、首枚 logits 和实际验收 ID。图回放阶段用已有设备探针独立记录，不能假定上述 Python hook 逐步触发。

交接时保留版本与配置、每组异常数和总数、故障步与正常步的同卡日志、第一处差异及有效采样行。结束后撤下调试副本的接线和搜索路径，恢复原启动方式。不要将调试结果计入性能验收。
