/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>

namespace optiling {

// tilingKey 编码:
//   bit0: IS_VARLEN (1=有 cu_seqlens, 0=定长)
//   bit1: USE_G     (1=有 g_cumsum, 当前总置 1; 保留位)
//   bit2: K_DTYPE   (0=fp16, 1=bf16; 当前只支持 fp16, 总置 0)
// arch22 固定, K_dim<=128 固定 (host 端 TORCH_CHECK 保证)
BEGIN_TILING_DATA_DEF(AscendcChunkKktTilingData)
TILING_DATA_FIELD_DEF(int64_t, T);                 // 序列长度 (定长) 或最大 seg 长度
TILING_DATA_FIELD_DEF(int64_t, B);                 // batch
TILING_DATA_FIELD_DEF(int64_t, H);                 // head 数 (= H_gqa)
TILING_DATA_FIELD_DEF(int64_t, Hg);                // head group 数 (K 的 head 数)
TILING_DATA_FIELD_DEF(int64_t, K);                 // K_dim (<=128)
TILING_DATA_FIELD_DEF(int64_t, BT);                // chunk size = 64
TILING_DATA_FIELD_DEF(int64_t, numCore);           // AICore 数 (MIX 模式 = AIC 数)
TILING_DATA_FIELD_DEF(int64_t, taskNum);           // = NT * B * Hg
TILING_DATA_FIELD_DEF(int64_t, bhgStep);           // = B * Hg
TILING_DATA_FIELD_DEF(int64_t, ntTotal);           // chunk 总数
TILING_DATA_FIELD_DEF(uint32_t, tilingKey);        // 分支编码
TILING_DATA_FIELD_DEF(int64_t, kktWorkspaceOffset); // K@K^T 结果 GM workspace 偏移 (Cube→Vec 传递)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AscendcChunkKkt, AscendcChunkKktTilingData)

struct AscendcChunkKktCompileInfo {};

} // namespace optiling
