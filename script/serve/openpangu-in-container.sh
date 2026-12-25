#!/usr/bin/env bash
# openPangu-2.0-Flash on vLLM-Ascend: the command the main-branch launcher builds with its
# default settings (PROFILE=mtp, BATCH_TOKENS=4096, KV_STORE=paired, PREFIX_CACHING=0,
# SINK_FUSION=0, ASYNC_SCHEDULING=0). Run it inside the development container.
set -euo pipefail

model=/project/weights/openPangu-2.0-Flash-W4A8-ssz
port=18082
cd /project

# Code: the service imports vLLM and vLLM-Ascend from the project's source tree.
export PYTHONPATH="/project/runtime:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1      # make TP reductions reproducible
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo HCCL_IF_IP=127.0.0.1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_CACHE_ROOT=/project/cache/vllm

# vLLM-Ascend's own CANN operators (used by the fused mHC kernel).
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"

# With MTP3 every decode step verifies 4 tokens per request, so the graph batch
# sizes are 4, 8, 16 and 32 tokens (1 to 8 requests).
exec vllm serve "$model" \
    --host 127.0.0.1 --port "$port" --served-model-name openpangu-flash \
    --tensor-parallel-size 4 --data-parallel-size 1 --enable-expert-parallel \
    --trust-remote-code --quantization ascend --dtype bfloat16 \
    --enable-chunked-prefill --no-enable-prefix-caching \
    --max-model-len 131072 --max-num-batched-tokens 4096 --max-num-seqs 8 \
    --gpu-memory-utilization 0.85 \
    --no-async-scheduling --generation-config vllm \
    --cudagraph-metrics --block-size 128 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32]}' \
    --additional-config '{"openpangu_fuse_mhc":true,"openpangu_paged_mla":true,"openpangu_kv_store":"paired"}'
