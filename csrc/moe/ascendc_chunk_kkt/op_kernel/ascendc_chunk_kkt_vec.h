/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

// Vector kernel (AIV 侧): 从 GM workspace 取 K@K^T (fp32) -> ApplyGate -> ApplyBeta -> ApplyTrilMask -> CopyOut A
// 复用 ascend-kernel 已验证的 V 核逻辑 (rel_err=1e-7 vs CPU ref)
// 改动: K@K^T 不再标量计算, 改为从 GM workspace DataCopy 进 UB

#pragma once

#include "kernel_operator.h"
#include "ascendc_chunk_kkt_struct.h"

// CrossCoreWaitFlag/SetFlag 直接用 AscendC 原生 API (kernel_operator.h 已提供 PIPE_MTE3/pipe_t)

namespace AscendcChunkKktNs {

constexpr int32_t CHUNK_SIZE = 64;
constexpr int32_t CHUNK_SQ = CHUNK_SIZE * CHUNK_SIZE;
constexpr int32_t K_DIM_MAX = 128;
constexpr int32_t H_MAX = 32;

// CrossCore flag (与 cube.h 一致)
constexpr uint8_t FLAG_CUBE_DONE_0 = 0;
constexpr uint8_t FLAG_CUBE_DONE_1 = 1;
constexpr uint8_t FLAG_VEC_DONE_0 = 2;
constexpr uint8_t FLAG_VEC_DONE_1 = 3;

// 跨队列同步 helper (arch22: S 队列 scalar, V/MTE2 队列 vector/copy)
template <AscendC::HardEvent evt>
__aicore__ inline void SyncWait()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
    AscendC::SetFlag<evt>(eventId);
    AscendC::WaitFlag<evt>(eventId);
}

// CrossCoreWaitFlag/SetFlag wrapper (直接用 AscendC 原生 API, 接收 raw flagId)
__aicore__ inline void CrossCoreWait(uint8_t flagId)
{
    AscendC::CrossCoreWaitFlag(flagId);
}
__aicore__ inline void CrossCoreSetMte3(uint8_t flagId)
{
    AscendC::CrossCoreSetFlag<0x2, AscendC::PIPE_MTE3>(flagId);
}

class AscendcChunkKktVec {
public:
    __aicore__ inline AscendcChunkKktVec() {}

    __aicore__ inline void Init(
        GM_ADDR beta_gm, GM_ADDR g_gm, GM_ADDR A_gm,
        GM_ADDR cu_seqlens_gm, GM_ADDR chunk_indices_gm,
        GM_ADDR kkt_workspace_gm,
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
        groupSize_ = static_cast<int32_t>(H_ / Hg_);
        isVarlen_ = (tiling_data->tilingKey & 0x1) != 0;

        betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(beta_gm));
        gGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(g_gm));
        AGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(A_gm));
        kktWsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kkt_workspace_gm));
        if (isVarlen_) {
            cuSeqlensGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(cu_seqlens_gm));
            chunkIndicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(chunk_indices_gm));
        }
        perTaskWsElems_ = CHUNK_SQ;

        // UB 分配
        constexpr int32_t CHUNK_BYTES = CHUNK_SIZE * sizeof(float);
        constexpr int32_t CHUNK_SQ_BYTES = CHUNK_SQ * sizeof(float);
        constexpr int32_t BETA_BLOCK_HALF_BYTES = CHUNK_SIZE * H_MAX * sizeof(half);
        constexpr int32_t BETA_BLOCK_FP32_BYTES = CHUNK_SIZE * H_MAX * sizeof(float);

        pipe.InitBuffer(aBuf, CHUNK_SQ_BYTES);          // 16KB K@K^T 结果 (从 GM DataCopy 进)
        pipe.InitBuffer(gDiffExpBuf, CHUNK_SQ_BYTES);   // 16KB exp(g_diff)
        pipe.InitBuffer(trilMaskBuf, CHUNK_SQ_BYTES);   // 16KB tril mask 常量
        pipe.InitBuffer(betaBuf, CHUNK_BYTES);          // 256B beta [CHUNK_SIZE] fp32
        pipe.InitBuffer(gBuf, CHUNK_BYTES);             // 256B g [CHUNK_SIZE] fp32
        pipe.InitBuffer(betaBlockBuf, BETA_BLOCK_HALF_BYTES);
        pipe.InitBuffer(betaBlockFp32Buf, BETA_BLOCK_FP32_BYTES);

        // 生成 trilMask 常量 (严格下三角: i>j=1, 否则=0)
        auto trilMask = trilMaskBuf.Get<float>();
        trilMask.SetSize(CHUNK_SQ);
        for (int32_t i = 0; i < CHUNK_SIZE; ++i) {
            for (int32_t j = 0; j < CHUNK_SIZE; ++j) {
                trilMask.SetValue(i * CHUNK_SIZE + j, (i > j) ? 1.0f : 0.0f);
            }
        }
        SyncWait<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = AscendC::GetBlockIdx();
        uint32_t coreNum = AscendC::GetBlockNum();
        // MIX: AIV 用 blockIdx/subBlockNum 映射到对应 AIC
        // 简化: AIV 直接按 coreIdx 轮询 task (与 Cube 一致)
        for (int32_t taskId = static_cast<int32_t>(coreIdx);
             taskId < taskNum_;
             taskId += static_cast<int32_t>(coreNum)) {
            ProcessTask(taskId);
        }
        // 通知 Cube: Vec 完成 (避免 flag 泄漏)
        CrossCoreSetMte3(FLAG_VEC_DONE_0);
        CrossCoreSetMte3(FLAG_VEC_DONE_1);
    }

private:
    __aicore__ inline void ProcessTask(int32_t taskId)
    {
        int32_t i_t_i = taskId / bhgStep_;
        int32_t i_bhg = taskId % bhgStep_;
        int32_t i_b = i_bhg / Hg_;
        int32_t i_hg = i_bhg % Hg_;

        int32_t bos, T_seg, i_t;
        if (isVarlen_) {
            SyncWait<AscendC::HardEvent::MTE2_S>();
            int32_t seg_idx = chunkIndicesGm.GetValue(i_t_i * 2);
            int32_t chunk_idx = chunkIndicesGm.GetValue(i_t_i * 2 + 1);
            bos = static_cast<int32_t>(cuSeqlensGm.GetValue(seg_idx));
            int32_t eos = static_cast<int32_t>(cuSeqlensGm.GetValue(seg_idx + 1));
            T_seg = eos - bos;
            i_t = chunk_idx;
        } else {
            // 定长路径: bos=0 (b*T 项已在 (b*T + ...) 公式内, 不重复加)
            // 修正 v1 标量版曾写成 bos=i_b*T 导致 b*T 双计 (被 B=1 测试掩盖, B>=2 报 max_err=0.279)
            bos = 0;
            T_seg = static_cast<int32_t>(T_);
            i_t = i_t_i;
        }
        if (T_seg <= 0) return;

        int32_t chunk_bos = i_t * CHUNK_SIZE;
        int32_t seg_len = T_seg - chunk_bos;
        if (seg_len <= 0) return;
        int32_t eff_bt = (seg_len < CHUNK_SIZE) ? seg_len : CHUNK_SIZE;

        for (int32_t h_in_g = 0; h_in_g < groupSize_; ++h_in_g) {
            int32_t i_h = i_hg * groupSize_ + h_in_g;
            ProcessHead(i_b, bos, chunk_bos, i_h, eff_bt, taskId);
        }
    }

    __aicore__ inline void ProcessHead(int32_t b, int32_t bos, int32_t chunk_bos,
                                       int32_t h, int32_t eff_bt, int32_t taskId)
    {
        // 1. 从 GM workspace 取 K@K^T 结果 (Cube 已算好)
        auto aLocal = aBuf.Get<float>();
        aLocal.SetSize(CHUNK_SQ);
        // ping/pong stream (与 Cube 一致)
        uint8_t streamId = static_cast<uint8_t>(taskId & 1);
        uint8_t cubeDoneFlag = (streamId == 0) ? FLAG_CUBE_DONE_0 : FLAG_CUBE_DONE_1;
        uint8_t vecDoneFlag = (streamId == 0) ? FLAG_VEC_DONE_0 : FLAG_VEC_DONE_1;

        CrossCoreWait(cubeDoneFlag);
        // 等 Cube fixpipe 写完 GM (MTE3_MTE2 同步)
        // 简化: CrossCoreWait 已隐含, 不再加 MTE3_MTE2

        int64_t ws_elem_offset = static_cast<int64_t>(taskId) * perTaskWsElems_;
        // DataCopy 整个 [CHUNK_SIZE, CHUNK_SIZE] fp32 = 16KB
        int32_t copyCountAligned = (CHUNK_SQ + 7) / 8 * 8;
        AscendC::DataCopy(aLocal, kktWsGm[ws_elem_offset], copyCountAligned);
        SyncWait<AscendC::HardEvent::MTE2_V>();

        // 2. CopyIn beta, g_cumsum (复用已验证的连续读方案)
        auto bBetaLocal = betaBuf.Get<float>();
        bBetaLocal.SetSize(CHUNK_SIZE);
        auto gLocal = gBuf.Get<float>();
        gLocal.SetSize(CHUNK_SIZE);
        CopyInBetaG(b, bos + chunk_bos, h, eff_bt, bBetaLocal, gLocal);
        SyncWait<AscendC::HardEvent::V_S>();

        // 3. ApplyGate (aLocal *= exp(g_diff))
        ApplyGate(aLocal, gLocal, eff_bt);
        // 4. ApplyBeta (aLocal[i,:] *= beta[i])
        ApplyBeta(aLocal, bBetaLocal, eff_bt);
        // 5. ApplyTrilMask (下三角)
        ApplyTrilMask(aLocal, eff_bt);
        // 6. CopyOut A
        CopyOutA(b, bos, chunk_bos, h, aLocal, eff_bt);

        // 通知 Cube: Vec 完成, 可复用 workspace
        CrossCoreSetMte3(vecDoneFlag);
    }

    __aicore__ inline void CopyInBetaG(int32_t b, int32_t token_bos, int32_t h,
                                       int32_t eff_bt,
                                       AscendC::LocalTensor<float> &bBetaLocal,
                                       AscendC::LocalTensor<float> &gLocal)
    {
        // 复用已验证的连续读整段方案 (debug-log 03)
        int32_t total_half = eff_bt * static_cast<int32_t>(H_);
        int32_t block_len_bytes = total_half * static_cast<int32_t>(sizeof(half));
        int32_t castCountAligned = (total_half + 7) / 8 * 8;
        int64_t row_start_elem = (static_cast<int64_t>(b) * T_ + token_bos) * H_;

        AscendC::DataCopyExtParams copyParams(
            1, static_cast<uint32_t>(block_len_bytes), 0, 0, 0);
        AscendC::DataCopyPadExtParams<half> padParams{false, 0, 0, 0};

        auto blockHalf = betaBlockBuf.Get<half>();
        blockHalf.SetSize(total_half);
        auto blockFp32 = betaBlockFp32Buf.Get<float>();
        blockFp32.SetSize(total_half);

        // beta
        AscendC::DataCopyPad(blockHalf, betaGm[row_start_elem], copyParams, padParams);
        SyncWait<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(blockFp32, blockHalf, AscendC::RoundMode::CAST_NONE, castCountAligned);
        SyncWait<AscendC::HardEvent::V_S>();
        for (int32_t i = 0; i < eff_bt; ++i) {
            bBetaLocal.SetValue(i, blockFp32.GetValue(i * static_cast<int32_t>(H_) + h));
        }
        SyncWait<AscendC::HardEvent::S_V>();

        // g_cumsum
        AscendC::DataCopyPad(blockHalf, gGm[row_start_elem], copyParams, padParams);
        SyncWait<AscendC::HardEvent::MTE2_V>();
        AscendC::Cast(blockFp32, blockHalf, AscendC::RoundMode::CAST_NONE, castCountAligned);
        SyncWait<AscendC::HardEvent::V_S>();
        for (int32_t i = 0; i < eff_bt; ++i) {
            gLocal.SetValue(i, blockFp32.GetValue(i * static_cast<int32_t>(H_) + h));
        }
        SyncWait<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void ApplyGate(AscendC::LocalTensor<float> &aLocal,
                                     AscendC::LocalTensor<float> &gLocal, int32_t eff_bt)
    {
        auto gDiffExp = gDiffExpBuf.Get<float>();
        gDiffExp.SetSize(CHUNK_SQ);
        AscendC::Duplicate<float>(gDiffExp, 0.0f, CHUNK_SQ);
        SyncWait<AscendC::HardEvent::V_S>();
        for (int32_t i = 0; i < eff_bt; ++i) {
            float gi = gLocal.GetValue(i);
            for (int32_t j = 0; j < eff_bt; ++j) {
                float gj = gLocal.GetValue(j);
                gDiffExp.SetValue(i * CHUNK_SIZE + j, gi - gj);
            }
        }
        SyncWait<AscendC::HardEvent::S_V>();
        AscendC::Exp(gDiffExp, gDiffExp, CHUNK_SQ);
        AscendC::Mul(aLocal, aLocal, gDiffExp, CHUNK_SQ);
    }

    __aicore__ inline void ApplyBeta(AscendC::LocalTensor<float> &aLocal,
                                     AscendC::LocalTensor<float> &bBetaLocal, int32_t eff_bt)
    {
        SyncWait<AscendC::HardEvent::V_S>();
        for (int32_t i = 0; i < eff_bt; ++i) {
            float beta_i = bBetaLocal.GetValue(i);
            for (int32_t j = 0; j < eff_bt; ++j) {
                float v = aLocal.GetValue(i * CHUNK_SIZE + j);
                aLocal.SetValue(i * CHUNK_SIZE + j, v * beta_i);
            }
        }
        SyncWait<AscendC::HardEvent::S_V>();
    }

    __aicore__ inline void ApplyTrilMask(AscendC::LocalTensor<float> &aLocal, int32_t eff_bt)
    {
        auto trilMask = trilMaskBuf.Get<float>();
        trilMask.SetSize(CHUNK_SQ);
        AscendC::Mul(aLocal, aLocal, trilMask, CHUNK_SQ);
        SyncWait<AscendC::HardEvent::V_MTE3>();
    }

    __aicore__ inline void CopyOutA(int32_t b, int32_t bos, int32_t chunk_bos, int32_t h,
                                    AscendC::LocalTensor<float> &aLocal, int32_t eff_bt)
    {
        // A [B,T,H,CHUNK_SIZE] fp32: A[b, bos+chunk_bos : bos+chunk_bos+eff_bt, h, 0:CHUNK_SIZE]
        AscendC::DataCopyExtParams copyParams(
            static_cast<uint16_t>(eff_bt),
            static_cast<uint32_t>(CHUNK_SIZE * sizeof(float)),
            0,
            static_cast<uint32_t>((H_ - 1) * CHUNK_SIZE * sizeof(float)),
            0);
        int64_t byte_offset = ((static_cast<int64_t>(b) * T_ + bos + chunk_bos) * H_ + h)
                              * CHUNK_SIZE * sizeof(float);
        AscendC::DataCopyPad(AGm[byte_offset], aLocal.template ReinterpretCast<uint8_t>(), copyParams);
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> aBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gDiffExpBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> trilMaskBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> gBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaBlockBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> betaBlockFp32Buf;

    AscendC::GlobalTensor<half> betaGm, gGm;
    AscendC::GlobalTensor<uint8_t> AGm;
    AscendC::GlobalTensor<float> kktWsGm;
    AscendC::GlobalTensor<int64_t> cuSeqlensGm;
    AscendC::GlobalTensor<int32_t> chunkIndicesGm;

    int64_t T_, B_, H_, Hg_, K_dim_;
    int32_t numCore_, taskNum_, bhgStep_, groupSize_;
    bool isVarlen_;
    int64_t perTaskWsElems_;
};

} // namespace AscendcChunkKktNs
