/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "ascendc_chunk_kkt.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(AscendcChunkKkt);

const aclTensor *AscendcChunkKkt(
    const aclTensor *k,
    const aclTensor *beta,
    const aclTensor *g_cumsum,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    int64_t chunkSize,
    const aclTensor *AOut,
    aclOpExecutor *executor)
{
    L0_DFX(AscendcChunkKkt, k, beta, g_cumsum, cuSeqlensOptional, chunkIndicesOptional, chunkSize, AOut);

    // 可选输入: 透传 (nullptr 时 ADD_TO_LAUNCHER_LIST_AICORE 会处理)
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(AscendcChunkKkt,
        OP_INPUT(k, beta, g_cumsum, cuSeqlensOptional, chunkIndicesOptional),
        OP_OUTPUT(AOut),
        OP_ATTR(chunkSize));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return nullptr;
    }
    return AOut;
}

} // namespace l0op
