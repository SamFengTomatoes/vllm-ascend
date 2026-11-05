/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#include "aclnn_ascendc_chunk_kkt.h"
#include "ascendc_chunk_kkt.h"
#include <new>

#include "aclnn_kernels/contiguous.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {
extern const aclTensor *AscendcChunkKkt(
    const aclTensor *k, const aclTensor *beta, const aclTensor *g_cumsum,
    const aclTensor *cuSeqlensOptional, const aclTensor *chunkIndicesOptional,
    int64_t chunkSize, const aclTensor *AOut, aclOpExecutor *executor);
} // namespace l0op

#ifdef __cplusplus
extern "C" {
#endif

struct AscendcChunkKktParams {
    const aclTensor *k = nullptr;
    const aclTensor *beta = nullptr;
    const aclTensor *g_cumsum = nullptr;
    const aclTensor *cuSeqlensOptional = nullptr;
    const aclTensor *chunkIndicesOptional = nullptr;
    int64_t chunkSize = 64;
    const aclTensor *AOut = nullptr;
};

static aclnnStatus CheckNotNull(const AscendcChunkKktParams &p)
{
    CHECK_COND(p.k != nullptr, ACLNN_ERR_PARAM_NULLPTR, "k must not be nullptr.");
    CHECK_COND(p.beta != nullptr, ACLNN_ERR_PARAM_NULLPTR, "beta must not be nullptr.");
    CHECK_COND(p.g_cumsum != nullptr, ACLNN_ERR_PARAM_NULLPTR, "g_cumsum must not be nullptr.");
    CHECK_COND(p.AOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "AOut must not be nullptr.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const AscendcChunkKktParams &p)
{
    auto kShape = p.k->GetViewShape();
    auto betaShape = p.beta->GetViewShape();
    auto gShape = p.g_cumsum->GetViewShape();
    auto aShape = p.AOut->GetViewShape();

    // k [B,T,Hg,K]
    CHECK_COND(kShape.GetDimNum() == 4, ACLNN_ERR_PARAM_INVALID,
               "k must be 4D [B,T,Hg,K], got rank=%zu.", kShape.GetDimNum());
    // beta [B,T,H], g [B,T,H]
    CHECK_COND(betaShape.GetDimNum() == 3 && gShape.GetDimNum() == 3,
               ACLNN_ERR_PARAM_INVALID, "beta/g_cumsum must be 3D [B,T,H].");
    // A [B,T,H,64]
    CHECK_COND(aShape.GetDimNum() == 4, ACLNN_ERR_PARAM_INVALID,
               "A must be 4D [B,T,H,64].");

    int64_t B = kShape.GetDim(0);
    int64_t T = kShape.GetDim(1);
    int64_t Hg = kShape.GetDim(2);
    int64_t K_dim = kShape.GetDim(3);
    int64_t H = betaShape.GetDim(2);

    CHECK_COND(betaShape.GetDim(0) == B && betaShape.GetDim(1) == T && betaShape.GetDim(2) == H,
               ACLNN_ERR_PARAM_INVALID, "beta shape must match k [B,T,H].");
    CHECK_COND(gShape.GetDim(0) == B && gShape.GetDim(1) == T && gShape.GetDim(2) == H,
               ACLNN_ERR_PARAM_INVALID, "g_cumsum shape must match beta.");
    CHECK_COND(H % Hg == 0, ACLNN_ERR_PARAM_INVALID, "GQA: H %% Hg != 0.");
    CHECK_COND(K_dim <= 128, ACLNN_ERR_PARAM_INVALID, "K_dim must be <= 128.");
    CHECK_COND(aShape.GetDim(0) == B && aShape.GetDim(1) == T && aShape.GetDim(2) == H && aShape.GetDim(3) == 64,
               ACLNN_ERR_PARAM_INVALID, "A shape must be [B,T,H,64].");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const AscendcChunkKktParams &p)
{
    CHECK_COND(p.k->GetDataType() == DataType::DT_FLOAT16,
               ACLNN_ERR_PARAM_INVALID, "k dtype must be float16 (bf16 not supported in v1).");
    CHECK_COND(p.beta->GetDataType() == DataType::DT_FLOAT16 && p.g_cumsum->GetDataType() == DataType::DT_FLOAT16,
               ACLNN_ERR_PARAM_INVALID, "beta/g_cumsum dtype must match k (float16).");
    CHECK_COND(p.AOut->GetDataType() == DataType::DT_FLOAT,
               ACLNN_ERR_PARAM_INVALID, "A dtype must be float32.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const AscendcChunkKktParams &p)
{
    aclnnStatus st;
    st = CheckNotNull(p); if (st != ACLNN_SUCCESS) return st;
    st = CheckShape(p);   if (st != ACLNN_SUCCESS) return st;
    st = CheckDtype(p);   if (st != ACLNN_SUCCESS) return st;
    if (p.chunkSize != 64) {
        OP_LOGE("AscendcChunkKkt", "chunk_size must be 64, got %ld", p.chunkSize);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus DataContiguous(const AscendcChunkKktParams &p, aclOpExecutor *executor)
{
    // 透传: ADD_TO_LAUNCHER_LIST_AICORE 不要求 contiguous, kernel 内用 DataCopyPad 处理非对齐
    // 简化: 不强制 contiguous (def.cpp 已 AutoContiguous, aclnn 层省略)
    (void)p; (void)executor;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAscendcChunkKktGetWorkspaceSize(
    const aclTensor *k,
    const aclTensor *beta,
    const aclTensor *g_cumsum,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    int64_t chunkSize,
    const aclTensor *AOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    OpToExecuteV2("AscendcChunkKkt", INPUT(k, beta, g_cumsum, cuSeqlensOptional, chunkIndicesOptional),
                  OUTPUT(AOut), ATTR(chunkSize));

    AscendcChunkKktParams params;
    params.k = k;
    params.beta = beta;
    params.g_cumsum = g_cumsum;
    params.cuSeqlensOptional = cuSeqlensOptional;
    params.chunkIndicesOptional = chunkIndicesOptional;
    params.chunkSize = chunkSize;
    params.AOut = AOut;

    aclnnStatus st = CheckParams(params);
    if (st != ACLNN_SUCCESS) { return st; }
    st = DataContiguous(params, *executor);
    if (st != ACLNN_SUCCESS) { return st; }

    CREATE_EXECUTOR(executor, st);
    if (st != ACLNN_SUCCESS) { return st; }

    l0op::AscendcChunkKkt(k, beta, g_cumsum, cuSeqlensOptional, chunkIndicesOptional,
                          chunkSize, AOut, *executor);

    *workspaceSize = (*executor)->GetWorkspaceSize();
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAscendcChunkKkt(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(AscendcChunkKkt);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
