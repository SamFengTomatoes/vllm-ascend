/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

// Cube kernel (AIC 侧): K @ K^T via BlockMmadTla
// K [B,T,Hg,K] fp16, 取一个 chunk 的 [CHUNK_SIZE, K_dim] 做 K @ K^T -> [CHUNK_SIZE, CHUNK_SIZE] fp32
// 结果 Fixpipe 到 GM workspace, Vector 侧取走做 ApplyGate/Beta/TrilMask

#pragma once

#include "kernel_operator.h"
#include "ascendc_chunk_kkt_struct.h"

// Catlass arch22 入口
#define CATLASS_ARCH 2201
#include "catlass/arch/arch.hpp"
#include "catlass/arch/cross_core_sync.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "moe/common/kernel_utils/block/block_mmad_pingpong_tla_multi.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/gemm/gemm_coord.hpp"
#include "catlass/layout/layout.hpp"
#include "tla/tensor.hpp"
#include "tla/layout.hpp"

namespace AscendcChunkKktNs {

using ArchTag = Catlass::Arch::AtlasA2;
constexpr int32_t CHUNK_SIZE = 64;
constexpr int32_t CHUNK_SQ = CHUNK_SIZE * CHUNK_SIZE;

// K@K^T: A=K (RowMajor [m,k]), B=K^T (ColumnMajor [k,n] 视图)
// L1/L0 tile: 128x128x128 (照 arch22 GDNFwdHTileShapes128, L0=L1)
struct L1TileShape { using Type = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<128>>; };
struct L0TileShape { using Type = tla::Shape<tla::Int<128>, tla::Int<128>, tla::Int<128>>; };

using DispatchPolicy = Catlass::Gemm::MmadPingpongTlaMulti<ArchTag, true, false>;

// K RowMajor: A 矩阵 [m=eff_bt, k=K_dim]
using KRowType = Catlass::Gemm::GemmType<half, Catlass::layout::RowMajor>;
// K^T ColumnMajor: B 矩阵 [k=K_dim, n=eff_bt] (ColumnMajor 视图, 无需显式转置)
using KColType = Catlass::Gemm::GemmType<half, Catlass::layout::ColumnMajor>;
// C fp32 RowMajor [m, n]
using CType = Catlass::Gemm::GemmType<float, Catlass::layout::RowMajor>;

using TileCopyKKt = Catlass::Gemm::Tile::PackedTileCopyTla<
    ArchTag, half, Catlass::layout::RowMajor,   // A: K RowMajor
    half, Catlass::layout::ColumnMajor,         // B: K^T ColumnMajor
    float, Catlass::layout::RowMajor>;          // C: fp32 RowMajor

using BlockMmadKKt = Catlass::Gemm::Block::BlockMmadTla<
    DispatchPolicy,
    typename L1TileShape::Type,
    typename L0TileShape::Type,
    half, half, float, void, TileCopyKKt>;

// CrossCore flag (4 个 id: cubeDone[0,1]=0,1; vecDone[0,1]=2,3)
constexpr uint8_t FLAG_CUBE_DONE_0 = 0;
constexpr uint8_t FLAG_CUBE_DONE_1 = 1;
constexpr uint8_t FLAG_VEC_DONE_0 = 2;
constexpr uint8_t FLAG_VEC_DONE_1 = 3;

class AscendcChunkKktCube {
public:
    __aicore__ inline AscendcChunkKktCube() {}

    __aicore__ inline void Init(
        GM_ADDR k_gm, GM_ADDR kkt_workspace_gm,
        __gm__ const AscendcChunkKktTilingData *tiling_data)
    {
        T_ = tiling_data->T;
        B_ = tiling_data->B;
        H_ = tiling_data->H;
        Hg_ = tiling_data->Hg;
        K_dim_ = tiling_data->K;
        numCore_ = static_cast<int32_t>(tiling_data->numCore);
        taskNum_ = static_cast<int32_t>(tiling_data->taskNum);
        bhgStep_ = static_cast<int32_t>(tiling_data->bhgStep);
        isVarlen_ = (tiling_data->tilingKey & 0x1) != 0;
        // NOTE: varlen 路径 Cube 侧需从 cu_seqlens 算 bos, 当前只实现定长, varlen 留待后续
        // (Cube 不直接读 cu_seqlens; varlen 时 host 应透传 bos 进 tiling 或走 chunk_indices)
        kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k_gm));
        kktWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kkt_workspace_gm));
        // workspace per task: CHUNK_SQ * sizeof(float) = 16KB, 512B 对齐
        perTaskWsElems_ = CHUNK_SQ;  // 4096 fp32 = 16KB
        perTaskWsBytesAligned_ = (CHUNK_SQ * sizeof(float) + 511) / 512 * 512;
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();

        // BlockMmadKKt 对象 (局部, 构造时传 resource)
        BlockMmadKKt blockMmadKKt(resource);

        // task 轮询: 每 core 处理 task_id, task_id+numCore, ...
        for (int32_t taskId = static_cast<int32_t>(coreIdx);
             taskId < taskNum_;
             taskId += static_cast<int32_t>(coreNum)) {
            ProcessTask(taskId, blockMmadKKt);
        }
        // 等最后一个 Vec 完成 (避免 flag 泄漏)
        AscendC::CrossCoreWaitFlag(FLAG_VEC_DONE_0);
        AscendC::CrossCoreWaitFlag(FLAG_VEC_DONE_1);
    }

private:
    __aicore__ inline void ProcessTask(int32_t taskId, BlockMmadKKt &blockMmadKKt)
    {
        // 解 task_id -> (i_t_i, i_b, i_hg)
        int32_t i_t_i = taskId / bhgStep_;
        int32_t i_bhg = taskId % bhgStep_;
        int32_t i_b = i_bhg / Hg_;
        int32_t i_hg = i_bhg % Hg_;

        // 定长路径 (varlen 后续补)
        // bos 仅用于 varlen; 定长路径 token 绝对索引 = i_b*T + chunk_bos (不再加 bos, 避免 b*T 双计)
        int32_t T_seg = static_cast<int32_t>(T_);
        int32_t i_t = i_t_i;

        int32_t chunk_bos = i_t * CHUNK_SIZE;
        int32_t seg_len = T_seg - chunk_bos;
        if (seg_len <= 0) return;
        int32_t eff_bt = (seg_len < CHUNK_SIZE) ? seg_len : CHUNK_SIZE;

        // K tile: [eff_bt, K_dim] 从 GM [B,T,Hg,K] 取
        // GM 偏移 (half 元素): (b*T + chunk_bos) * Hg*K + hg*K
        // 注: v1 标量版曾写成 (b*T + bos + chunk_bos) 导致 b*T 双计, 被 B=1 测试掩盖;
        //     这里修正 (bos 定长=i_b*T 已含在 b*T 项内, 不重复加)
        int64_t k_elem_offset = (static_cast<int64_t>(i_b) * T_ + chunk_bos) * Hg_ * K_dim_
                                + static_cast<int64_t>(i_hg) * K_dim_;
        // K RowMajor layout: shape [eff_bt, K_dim], stride [Hg*K, 1]
        auto kLayout = tla::MakeLayout(
            tla::MakeShape(static_cast<int64_t>(eff_bt), static_cast<int64_t>(K_dim_)),
            tla::MakeStride(static_cast<int64_t>(Hg_ * K_dim_), tla::Int<1>{}));
        auto tensorK = tla::MakeTensor(kGm[k_elem_offset], kLayout, Catlass::Arch::PositionGM{});

        // K^T: 同一块 K 的 ColumnMajor 视图, shape [K_dim, eff_bt]
        // stride [1, Hg*K] (ColumnMajor: stride<0>=1)
        auto kTLayout = tla::MakeLayout(
            tla::MakeShape(static_cast<int64_t>(K_dim_), static_cast<int64_t>(eff_bt)),
            tla::MakeStride(tla::Int<1>{}, static_cast<int64_t>(Hg_ * K_dim_)));
        auto tensorKT = tla::MakeTensor(kGm[k_elem_offset], kTLayout, Catlass::Arch::PositionGM{});

        // C: GM workspace [eff_bt, eff_bt] fp32, RowMajor
        int64_t ws_elem_offset = static_cast<int64_t>(taskId) * perTaskWsElems_;
        auto cLayout = tla::MakeLayout(
            tla::MakeShape(static_cast<int64_t>(eff_bt), static_cast<int64_t>(eff_bt)),
            tla::MakeStride(static_cast<int64_t>(eff_bt), tla::Int<1>{}));
        auto tensorC = tla::MakeTensor(kktWsGm[ws_elem_offset], cLayout, Catlass::Arch::PositionGM{});

        // GemmCoord: m=eff_bt, n=eff_bt, k=K_dim
        Catlass::GemmCoord shape{eff_bt, eff_bt, K_dim_};

        // tile 取整个 chunk (不切 tile, 因为 eff_bt<=64<=128, K_dim<=128<=128)
        auto tensorBlockK = GetTile(tensorK, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.k()));
        auto tensorBlockKT = GetTile(tensorKT, tla::MakeCoord(0, 0), tla::MakeShape(shape.k(), shape.n()));
        auto tensorBlockC = GetTile(tensorC, tla::MakeCoord(0, 0), tla::MakeShape(shape.m(), shape.n()));

        // ping/pong stream (单 task 不乒乓, 用 stream 0)
        uint8_t streamId = static_cast<uint8_t>(taskId & 1);
        uint8_t cubeDoneFlag = (streamId == 0) ? FLAG_CUBE_DONE_0 : FLAG_CUBE_DONE_1;
        uint8_t vecDoneFlag = (streamId == 0) ? FLAG_VEC_DONE_0 : FLAG_VEC_DONE_1;

        // 等上一轮 Vec 腾出 workspace
        AscendC::CrossCoreWaitFlag(vecDoneFlag);

        // BlockMmadTla 三件套
        blockMmadKKt.preSetFlags();
        blockMmadKKt(tensorBlockK, tensorBlockKT, tensorBlockC, shape);
        blockMmadKKt.finalWaitFlags();

        // 通知 Vec: Cube 写完 workspace
        AscendC::CrossCoreSetFlag<0x2, AscendC::PIPE_FIX>(cubeDoneFlag);
    }

    Catlass::Arch::Resource<ArchTag> resource;

    AscendC::GlobalTensor<half> kGm;
    AscendC::GlobalTensor<float> kktWsGm;
    // varlen 未实现: cuSeqlensGm 占位删除 (Cube 定长路径不需读 cu_seqlens)

    int64_t T_, B_, H_, Hg_, K_dim_;
    int32_t numCore_, taskNum_, bhgStep_;
    bool isVarlen_;
    int64_t perTaskWsElems_;
    int64_t perTaskWsBytesAligned_;
};

} // namespace AscendcChunkKktNs
