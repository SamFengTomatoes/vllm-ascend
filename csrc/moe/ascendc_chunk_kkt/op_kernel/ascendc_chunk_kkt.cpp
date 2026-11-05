/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

/*!
 * \file ascendc_chunk_kkt.cpp
 * \brief MIX kernel 入口: K@K^T (Cube) + ApplyGate/Beta/TrilMask (Vector)
 *
 * K [B,T,Hg,K] fp16, beta/g_cumsum [B,T,H] fp16, A [B,T,H,64] fp32 严格下三角
 * chunk_size=64, arch22 (910B), K_dim<=128.
 *
 * MIX 模式: KERNEL_TYPE_MIX_AIC_1_2 + if ASCEND_IS_AIC / if ASCEND_IS_AIV 分流。
 * Cube (AIC): BlockMmadTla K@K^T -> L0C fp32 -> Fixpipe -> GM workspace
 * Vector (AIV): GM workspace -> UB -> ApplyGate/Beta/TrilMask -> GM A
 */

#include "kernel_operator.h"
#include "ascendc_chunk_kkt_struct.h"

// 只 arch22 (ascend910b), 不分支
#include "ascendc_chunk_kkt_cube.h"
#include "ascendc_chunk_kkt_vec.h"

using namespace AscendcChunkKktNs;

extern "C" __global__ __aicore__ void ascendc_chunk_kkt(
    GM_ADDR k, GM_ADDR beta, GM_ADDR g_cumsum,
    GM_ADDR cu_seqlens, GM_ADDR chunk_indices,
    GM_ADDR A, GM_ADDR workspace, GM_ADDR tiling)
{
    // MIX 模式: 1 AIC 配 2 AIV, blockDim = GetCoreNumAic()
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

    __gm__ const AscendcChunkKktTilingData *__restrict tilingData =
        reinterpret_cast<__gm__ const AscendcChunkKktTilingData *__restrict>(tiling);

    // workspace 起始即 K@K^T 区 (tiling.kktWorkspaceOffset=0)
    GM_ADDR kktWorkspace = workspace;

    if ASCEND_IS_AIC {
        // Cube 侧: 只构造 Cube 对象 (Vec 对象含 UB buffer, 不能在 AIC 构造)
        AscendcChunkKktCube cube;
        cube.Init(k, kktWorkspace, tilingData);
        cube.Process();
    }

    if ASCEND_IS_AIV {
        // Vector 侧: 只构造 Vec 对象 (Cube 对象含 L1/L0 buffer, 不能在 AIV 构造)
        AscendcChunkKktVec vec;
        vec.Init(beta, g_cumsum, A, cu_seqlens, chunk_indices,
                 kktWorkspace, tilingData);
        vec.Process();
    }
}
