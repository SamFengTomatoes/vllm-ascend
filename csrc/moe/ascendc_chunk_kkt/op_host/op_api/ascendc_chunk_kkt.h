/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#ifndef OP_API_INC_ASCENDC_CHUNK_KKT_H
#define OP_API_INC_ASCENDC_CHUNK_KKT_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace l0op {
// l0op 函数声明 (定义在 ascendc_chunk_kkt.cpp)
const aclTensor *AscendcChunkKkt(
    const aclTensor *k,
    const aclTensor *beta,
    const aclTensor *g_cumsum,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    int64_t chunkSize,
    const aclTensor *AOut,
    aclOpExecutor *executor);
} // namespace l0op

#ifdef __cplusplus
}
#endif

#endif
