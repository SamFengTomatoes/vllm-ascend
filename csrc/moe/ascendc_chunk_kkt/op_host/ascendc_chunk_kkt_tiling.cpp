/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#include "ascendc_chunk_kkt_tiling.h"
#include <register/op_impl_registry.h>
#include <vector>
#include "tiling_base/tiling_templates_registry.h"

namespace optiling {

// 输入索引 (必须和 def.cpp 的 Input() 顺序一致)
static constexpr size_t INPUT_K_IDX = 0;
static constexpr size_t INPUT_BETA_IDX = 1;
static constexpr size_t INPUT_G_IDX = 2;
static constexpr size_t INPUT_SEQLENS_IDX = 3;
static constexpr size_t INPUT_CHUNK_INDICES_IDX = 4;

// 属性索引
static constexpr size_t ATTR_CHUNK_SIZE_IDX = 0;

// 维度索引: k [B,T,Hg,K]
static constexpr size_t DIM_BATCH = 0;
static constexpr size_t DIM_SEQLEN = 1;
static constexpr size_t DIM_HEAD_NUM = 2;   // k: Hg
static constexpr size_t DIM_HEAD_DIM = 3;   // k: K_dim

static constexpr int64_t BT_DEFAULT = 64;
static constexpr int64_t K_DIM_MAX = 128;

ge::graphStatus Tiling4AscendcChunkKkt(gert::TilingContext *context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4AscendcChunkKkt start.");
    AscendcChunkKktTilingData tiling;

    // ---- 读输入 shape ----
    auto kShape = context->GetOptionalInputShape(INPUT_K_IDX)->GetStorageShape();
    auto betaShape = context->GetOptionalInputShape(INPUT_BETA_IDX)->GetStorageShape();

    int64_t B = kShape.GetDim(DIM_BATCH);
    int64_t T = kShape.GetDim(DIM_SEQLEN);
    int64_t Hg = kShape.GetDim(DIM_HEAD_NUM);
    int64_t K_dim = kShape.GetDim(DIM_HEAD_DIM);
    int64_t H = betaShape.GetDim(DIM_HEAD_NUM);

    // ---- 校验 ----
    if (K_dim > K_DIM_MAX) {
        OP_LOGE(context->GetNodeName(), "K_dim=%ld exceeds max %ld", K_dim, K_DIM_MAX);
        return ge::GRAPH_FAILED;
    }
    if (H % Hg != 0) {
        OP_LOGE(context->GetNodeName(), "GQA: H=%ld %% Hg=%ld != 0", H, Hg);
        return ge::GRAPH_FAILED;
    }

    // ---- 属性 ----
    auto attrPtr = context->GetAttrs();
    int64_t chunkSize = *(attrPtr->GetAttrPointer<int64_t>(ATTR_CHUNK_SIZE_IDX));
    if (chunkSize != BT_DEFAULT) {
        OP_LOGE(context->GetNodeName(), "chunk_size must be %ld, got %ld", BT_DEFAULT, chunkSize);
        return ge::GRAPH_FAILED;
    }

    // ---- varlen 判定 ----
    auto cuSeqlensTensor = context->GetOptionalInputTensor(INPUT_SEQLENS_IDX);
    auto chunkIndicesTensor = context->GetOptionalInputTensor(INPUT_CHUNK_INDICES_IDX);
    bool is_varlen = cuSeqlensTensor != nullptr;

    // ---- chunk_indices: varlen 时若未提供, host 端生成 (简化: 要求调用方提供) ----
    // aclnn 层会处理 chunk_indices 的生成或透传, 这里只算 NT
    int64_t ntTotal;
    if (is_varlen) {
        // chunk_indices [NT, 2] 的行数 = NT
        if (chunkIndicesTensor != nullptr) {
            ntTotal = chunkIndicesTensor->GetStorageShape().GetDim(0);
        } else {
            // 从 cu_seqlens 算 NT (fallback)
            auto cuSeqlensHost = cuSeqlensTensor->GetData<int64_t>();
            int64_t num_seqs = cuSeqlensTensor->GetStorageShape().GetDim(0) - 1;
            ntTotal = 0;
            for (int64_t n = 0; n < num_seqs; ++n) {
                int64_t bos = cuSeqlensHost[n];
                int64_t eos = cuSeqlensHost[n + 1];
                int64_t seg_len = eos - bos;
                ntTotal += (seg_len + BT_DEFAULT - 1) / BT_DEFAULT;
            }
        }
    } else {
        ntTotal = (T + BT_DEFAULT - 1) / BT_DEFAULT;
    }

    // ---- 硬件参数: MIX 模式用 AIC 核数 ----
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t aicCoreNum = ascendcPlatform.GetCoreNumAic();
    if (aicCoreNum <= 0) {
        OP_LOGE(context->GetNodeName(), "GetCoreNumAic=%ld invalid", aicCoreNum);
        return ge::GRAPH_FAILED;
    }

    // ---- Block 级 tiling (GQA 复用: task = (chunk, batch, head_group)) ----
    int64_t bhgStep = B * Hg;
    int64_t taskNum = ntTotal * bhgStep;
    int64_t numCore = aicCoreNum;
    uint32_t blockDim = static_cast<uint32_t>(numCore);

    // ---- tilingKey 编码 ----
    uint32_t tilingKey = 0;
    if (is_varlen) tilingKey |= 0x1;
    // use_g 总置 1 (GDN 路径), bf16 不支持 (def.cpp 只声明 fp16)

    // ---- workspace: K@K^T 结果 GM workspace (Cube 写, Vec 读) ----
    // 每个 task 需 CHUNK_SIZE*CHUNK_SIZE*4 = 64*64*4 = 16KB fp32
    // 加 PING_PONG 双 buffer + 512B 对齐
    // 简化: 按 taskNum 分配 (每 task 独立 workspace, 无乒乓)
    constexpr int64_t CHUNK_SIZE = 64;
    constexpr int64_t CHUNK_SQ_BYTES = CHUNK_SIZE * CHUNK_SIZE * sizeof(float);
    constexpr int64_t ALIGN_BYTES = 512;
    int64_t perTaskBytes = (CHUNK_SQ_BYTES + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
    int64_t kktWorkspaceBytes = taskNum * perTaskBytes;

    // ---- 填充 tiling ----
    tiling.set_T(T);
    tiling.set_B(B);
    tiling.set_H(H);
    tiling.set_Hg(Hg);
    tiling.set_K(K_dim);
    tiling.set_BT(chunkSize);
    tiling.set_numCore(numCore);
    tiling.set_taskNum(taskNum);
    tiling.set_bhgStep(bhgStep);
    tiling.set_ntTotal(ntTotal);
    tiling.set_tilingKey(tilingKey);
    tiling.set_kktWorkspaceOffset(0);  // workspace 起始即 K@K^T 区

    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDim);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<size_t>(kktWorkspaceBytes);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    OP_LOGD(context->GetNodeName(), "ascendc_chunk_kkt: B=%ld T=%ld H=%ld Hg=%ld K=%ld ntTotal=%ld taskNum=%ld numCore=%ld workspaceBytes=%ld",
            B, T, H, Hg, K_dim, ntTotal, taskNum, numCore, kktWorkspaceBytes);
    OP_LOGD(context->GetNodeName(), "Tiling4AscendcChunkKkt end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForAscendcChunkKkt(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AscendcChunkKkt)
    .Tiling(Tiling4AscendcChunkKkt)
    .TilingParse<AscendcChunkKktCompileInfo>(TilingPrepareForAscendcChunkKkt);

} // namespace optiling
