# 映腾算子验证结果（910B4，2026-12-25）

环境：Ascend910B4，CANN 9.2.1，torch-npu 2.10.0.post7。模型权重为 4 位、激活为 8 位动态量化、隐层状态和 KV cache 为 BF16。验证使用 0 到 3 号卡：单算子测试用 0 号卡，通信测试用 4 张卡。所有耗时均为图捕获方式下的设备时间。

## 结论

可以引入的算子只有一个：`npu_scatter_pa_kv_cache`，用于写 KV cache。其余候选要么在 910B4 上没有速度优势，要么数据类型或接口与我们的模型不兼容。

## 逐项结果

| 算子 | 用途 | 机型与数据类型 | 实测结果 | 结论 |
|---|---|---|---|---|
| `npu_scatter_pa_kv_cache` | 写 KV cache | 文档标注支持 A2；支持 BF16；缓存布局与现用的一致 | 写入内容与现用算子完全相同。解码每次调用从 11.7 微秒降到 8.4 微秒；预填充连续写入 2048 行从约 335 微秒降到 23 微秒 | 可以引入 |
| `npu_mm_all_reduce_base` | 矩阵乘与全归约合并 | 文档标注支持 A2；支持 BF16 和 INT8 | 4 卡下可以调用，数值正确。但每次 92 到 95 微秒，而「矩阵乘加全归约」约 53 微秒 | 不引入 |
| `npu_rms_norm_quant_v2` | 归一化与量化合并 | 输出为 INT8 | 使用固定的量化系数；当前路径是逐 token 动态量化 | 不兼容，未上机测试 |
| `npu_kv_quant_sparse_flash_attention` | KV 量化后的稀疏注意力 | 文档标注支持 A2；INT8 分块量化 | 只返回注意力结果，不返回 softmax 的最大值与求和；模型的 sink 合并需要这两个值 | 不兼容，未上机测试 |
| `npu_mhc_pre`、`npu_mhc_sinkhorn`、`npu_mhc_post` | mHC | BF16 | 前置计算与 Sinkhorn 迭代分成两个算子；现用的 `npu_hc_pre_v2` 已把两者合并 | 不引入 |
| `npu_grouped_matmul_swiglu_quant_v2` | 专家矩阵乘与激活、量化合并 | 文档列有 8 位激活乘 4 位权重 | 服务器上留有这个算子对本模型专家形状的设备侧异常记录，Codex 因此改用了不融合的版本 | 已知在本机型上出错 |
| `npu_quant_lightning_indexer` | 量化的索引器 | INT8 | 未测试。索引器只占解码算子时间的 1.4%，收益有限 | 暂不引入 |
| `npu_fused_causal_conv1d` | 卷积 | BF16 | 未测试。当前路径已有融合的 Triton 核函数 | 暂不引入 |
| `npu_mla_prolog_v2` | MLA 的投影、归一化、位置编码和缓存写入合并 | BF16 | 模型在投影与归一化之间有卷积，结构与该算子不符 | 不兼容，未上机测试 |

## 本机 torch-npu 版本里不存在的算子

Omni-Infer 和官方技术报告用到的这些算子，在本机版本里找不到：

- `npu_ai_infra_mhc_pre_split_post_res`、`npu_ai_infra_mhc_sandwich_norm_post_preonly_v2`
- `npu_ai_infra_kv_rmsnorm_rope_cache_v2`
- `npu_mla`、`npu_moe_init_routing_v3`
- 通信协处理器对应的 `functional_all_reduce` 接口

官方报告里的 HiF8、MXFP4 等低精度格式是昇腾 950 的能力，文档标注的支持机型不包括 A2。

## 引入 `npu_scatter_pa_kv_cache` 的接入方式

- 缓存布局不变，仍是 `[块数, 128, 1, 维度]`，`cache_mode` 取 `Norm`。
- 位置编号与现在一致，即「块号 × 128 + 块内偏移」。
- key 和 value 两个参数可以传同一个缓存区。已实测：写入内容正确，其他位置不受影响。
- 需要修改的位置是 `vllm_ascend/ops/openpangu_paged.py` 里的 `_store` 函数。

## 预期收益

- 解码：每步约 114 次写入，每次节省约 3.3 微秒，每步约 0.4 毫秒，占解码步耗时的不到 1%。
- 预填充：每步 114 次写入，每次节省约 310 微秒，每步约 35 毫秒，约占预填充步耗时的 6%。

这些是单算子测试的推算值，还没有在完整模型上验证。

## 验证方法上的说明

- 算子文档取自算子库的最新主线，没有对应到本机的 torch-npu 版本，文档内容可能比本机版本更宽。因此所有结论以 910B4 上的实际调用为准。
- 昇腾知识图谱服务在验证期间不可用。
- 本次验证没有修改服务器上的项目源码。

## 验证脚本

本目录下的 `probe_ops.py`、`probe_ops2.py`、`probe_schemas.py`、`extract_support.py`、`check_scatter.py`、`mm_all_reduce.py`。
