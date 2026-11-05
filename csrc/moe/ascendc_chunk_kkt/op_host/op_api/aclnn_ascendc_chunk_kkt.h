/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * BSD 3-Clause License.
 */

#ifndef OP_API_INC_ACLNN_ASCENDC_CHUNK_KKT_H
#define OP_API_INC_ACLNN_ASCENDC_CHUNK_KKT_H
#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/* function: aclnnAscendcChunkKktGetWorkspaceSize
 * parameters (order aligned with Python API):
 *   k            : required, [B,T,Hg,K] fp16
 *   beta         : required, [B,T,H]   fp16
 *   g_cumsum     : required, [B,T,H]   fp16
 *   cuSeqlensOpt : optional, [num_seqs+1] int64
 *   chunkIndicesOpt : optional, [NT,2] int32
 *   chunkSize    : required, int64 (must be 64)
 *   AOut         : required, [B,T,H,64] fp32 output
 *   workspaceSize: output
 *   executor     : output
 */
__attribute__((visibility("default")))
aclnnStatus aclnnAscendcChunkKktGetWorkspaceSize(
    const aclTensor *k,
    const aclTensor *beta,
    const aclTensor *g_cumsum,
    const aclTensor *cuSeqlensOptional,
    const aclTensor *chunkIndicesOptional,
    int64_t chunkSize,
    const aclTensor *AOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/* function: aclnnAscendcChunkKkt
 *   workspace     : input
 *   workspaceSize : input
 *   executor      : input
 *   stream        : acl stream
 */
__attribute__((visibility("default")))
aclnnStatus aclnnAscendcChunkKkt(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
