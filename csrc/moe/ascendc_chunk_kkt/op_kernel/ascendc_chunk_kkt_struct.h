/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#pragma once

#include <cstdint>

// 与 host 端 tiling.h 字段一致 (kernel 侧 plain struct, 字段名小写)
struct AscendcChunkKktTilingData {
    int64_t T, B, H, Hg, K, BT;
    int64_t numCore, taskNum, bhgStep, ntTotal;
    uint32_t tilingKey;
    int64_t kktWorkspaceOffset;
};
