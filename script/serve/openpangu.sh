#!/usr/bin/env bash
# Run on the Ascend host. Keep the API on the container loopback interface.
set -euo pipefail
container=${CONTAINER:-openpangu2-flash-910b4-dev}
root=${PROJECT_DIR:-/kvcachepool/part1/openpangu2-flash-910b4}
cards=${CARDS:-4,5,6,7}
model=${MODEL:-/project/weights/openPangu-2.0-Flash-W4A8-ssz}
tp=${TP:-4}
port=${PORT:-18082}
length=${MAX_LEN:-131072}
name=openpangu-flash
profile=${PROFILE:-mtp}
budget=512
if [[ $profile == mtp || $profile == graph ]]; then budget=4096; fi
batch_tokens=${BATCH_TOKENS:-$budget}
prefix_caching=${PREFIX_CACHING:-0}
mome_mode=${MOME_MODE:-align}
[[ $mome_mode == align || $mome_mode == all ]] || exit 2
[[ $mome_mode != all || $prefix_caching == 1 ]] || exit 2
prefix_args=(--no-enable-prefix-caching)
if [[ "$prefix_caching" == 1 ]]; then
    [[ "$profile" == mtp || "$profile" == graph ]] || exit 2
    prefix_args=(--enable-prefix-caching --mamba-cache-mode "$mome_mode" --enable-prompt-tokens-details)
    if [[ $mome_mode == all ]]; then prefix_args+=(--mamba-block-size 128); fi
elif [[ "$prefix_caching" != 0 ]]; then
    exit 2
fi
profiler=${NPUPROFILE:-0}
profile_stack=${PROFILE_STACK:-0}
[[ $profile_stack == 0 || ( $profile_stack == 1 && $profiler == 1 ) ]] || exit 2
pack_tables=${PACK_BLOCK_TABLES:-1}
[[ $pack_tables == 0 || $pack_tables == 1 ]] || exit 2
[[ $profiler == 0 || $profiler == 1 ]] || exit 2
[[ "$batch_tokens" == 512 || ( "$batch_tokens" =~ ^(2048|4096)$ && ( "$profile" == mtp || "$profile" == graph ) ) ]] || exit 2
sink_fusion=${SINK_FUSION:-0}
async_scheduling=${ASYNC_SCHEDULING:-0}
omni_fia=${OMNI_FIA:-0}
share_fia_tiling=${SHARE_FIA_TILING:-0}
omni_prefill_fia=${OMNI_PREFILL_FIA:-0}
omni_mhc=${OMNI_MHC:-0}
share_rope=${SHARE_PREFILL_ROPE:-0}
batch_decode_rope=${BATCH_DECODE_ROPE:-0}
omni_root=
opt_args=
for flag in "$omni_fia" "$share_fia_tiling" "$omni_prefill_fia" "$omni_mhc" "$share_rope" "$batch_decode_rope"; do
    [[ $flag == 0 || $flag == 1 ]] || exit 2
done
if [[ $omni_fia == 1 ]]; then opt_args+=',"openpangu_omni_fia":true'; fi
if [[ $share_fia_tiling == 1 ]]; then
    if [[ $omni_fia != 1 ]]; then
        echo "SHARE_FIA_TILING=1 requires OMNI_FIA=1" >&2
        exit 2
    fi
    opt_args+=',"openpangu_share_fia_tiling":true'
fi
if [[ $omni_prefill_fia == 1 ]]; then opt_args+=',"openpangu_omni_prefill_fia":true'; fi
if [[ $omni_mhc == 1 ]]; then opt_args+=',"openpangu_omni_mhc":true'; fi
if [[ $share_rope == 1 ]]; then opt_args+=',"openpangu_share_prefill_rope":true'; fi
if [[ $batch_decode_rope == 1 ]]; then opt_args+=',"openpangu_batch_decode_rope":true'; fi
if [[ -n $opt_args && ( $profile != mtp || $tp != 4 ) ]]; then
    echo "OmniInfer experiments require PROFILE=mtp TP=4" >&2
    exit 2
fi
if [[ $omni_fia == 1 || $omni_prefill_fia == 1 || $omni_mhc == 1 ]]; then
    omni_root=${OMNI_ROOT:-}
    if [[ -n $omni_root && ( $omni_root != /* || $omni_root == *:* || /$omni_root/ == */../* ) ]]; then
        echo "OMNI_ROOT must be an absolute container path without ':' or '..' components" >&2
        exit 2
    fi
fi
[[ $sink_fusion == 0 || ( $sink_fusion == 1 && $profile == mtp ) ]] || exit 2
[[ $async_scheduling == 0 || $async_scheduling == 1 ]] || exit 2
scheduler=--no-async-scheduling
if [[ $async_scheduling == 1 ]]; then scheduler=--async-scheduling; fi
kv_store=${KV_STORE:-paired}
[[ $kv_store == paired || $kv_store == legacy ]] || exit 2
[[ $profile == trace || $profile == reference || $profile == hc || $profile == graph || $profile == mtp ]] || exit 2
[[ "$cards" =~ ^[0-9]+(,[0-9]+){3}$ && "$port" =~ ^[1-9][0-9]{3,4}$ && "$port" -le 65535 ]] || exit 2
[[ "$length" =~ ^[1-9][0-9]{2,5}$ && "$length" -ge 256 && "$length" -le 131072 ]] || exit 2
[[ "$tp" == 4 || "$tp" == 2 ]] || exit 2
[[ "$model" == /project/weights/* && "$model" != *..* ]] || exit 2
# Build one argv for the local preview, regular service and profiling runs.
batch=$batch_tokens
seqs=8
extras=()
case "$profile" in
    graph|mtp)
        draft=0
        if [[ $profile == graph && $prefix_caching == 1 ]]; then
            extras+=(--block-size 128)
        fi
        if [[ $profile == mtp ]]; then
            draft=3
            extras+=(--block-size 128)
            # Diagnostic runs only. Per-step graph statistics add host work.
            # extras+=(--cudagraph-metrics)
            extras+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$draft}")
        fi
        width=$((1 + draft))
        sizes="[$width,$((2 * width)),$((4 * width)),$((8 * width))]"
        extras+=(--compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":$sizes}")
        pack_arg=
        if [[ $pack_tables == 1 && $profile == mtp && $async_scheduling == 0 ]]; then
            pack_arg=',"openpangu_pack_block_tables":true'
        fi
        sink_arg=
        if [[ $sink_fusion == 1 ]]; then sink_arg=',"openpangu_fuse_sink":true'; fi
        extras+=(--additional-config "{\"openpangu_fuse_mhc\":true,\"openpangu_paged_mla\":true,\"openpangu_kv_store\":\"$kv_store\"${sink_arg}${pack_arg}${opt_args}}")
        ;;
    hc) extras+=(--enforce-eager --additional-config '{"openpangu_fuse_mhc":true}') ;;
    reference|trace)
        batch=256
        seqs=2
        extras+=(--enforce-eager)
        if [[ $profile == trace ]]; then extras+=(--worker-extension-cls trace_flash.Trace); fi
        ;;
esac
if [[ $profiler == 1 ]]; then
    stack=false
    if [[ $profile_stack == 1 ]]; then stack=true; fi
    extras+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/project/logs/npu-profile","torch_profiler_with_stack":'"$stack"',"ignore_frontend":true,"delay_iterations":2,"max_iterations":3}')
fi
command=(vllm serve "$model" --host 127.0.0.1 --port "$port" --served-model-name "$name"
    --tensor-parallel-size "$tp" --data-parallel-size "$((4 / tp))" --enable-expert-parallel
    --trust-remote-code --quantization ascend --dtype bfloat16
    --enable-chunked-prefill "${prefix_args[@]}" --max-model-len "$length"
    --max-num-batched-tokens "$batch" --max-num-seqs "$seqs" --gpu-memory-utilization 0.85
    "$scheduler" --generation-config vllm "${extras[@]}")
if [[ ${1:-} == config ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi
cd "$root"
[[ "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/project"}}{{.Source}}{{end}}{{end}}' "$container")" == "$(pwd -P)" ]] || {
    echo "Unexpected /project mount" >&2
    exit 1
}
run=(docker exec -e "ASCEND_VISIBLE_DEVICES=$cards" "$container")
pidfile="/project/logs/openpangu-$port.pid"
logfile="/project/logs/openpangu-$port.log"
status() {
    "${run[@]}" bash -ec '
        test -s "$1"
        read -r pid < "$1"
        [[ $pid =~ ^[1-9][0-9]*$ && $(ps -p "$pid" -o comm=) == vllm ]]
        ps -p "$pid" -o args= | grep -F -- "vllm serve $2 --host 127.0.0.1 --port $3 --served-model-name openpangu-flash " >/dev/null
        if [[ $4 == stop ]]; then
            kill -INT "$pid"
            for ((i=0;i<120;i++)); do
                if ! test -d "/proc/$pid"; then exit 0; fi
                sleep 1
            done
            echo "Process still present. Check logs." >&2
            exit 1
        fi
    ' _ "$pidfile" "$model" "$port" "$1"
}
health() {
    status health &&
    "${run[@]}" python3 -c '
from urllib.request import urlopen
import sys, json
base = "http://127.0.0.1:" + sys.argv[1]
with urlopen(base + "/health", timeout=10) as response:
    if response.status != 200:
        sys.exit(1)
with urlopen(base + "/v1/models", timeout=10) as response:
    if "openpangu-flash" not in {m["id"] for m in json.load(response)["data"]}:
        sys.exit(1)
print("openpangu-flash ready")
' "$port"
}
check_sources() {
    local branch repo
    branch=$(git -C src/vllm branch --show-current)
    if [[ $branch != feat/openpangu-omniinfer && ( -n $opt_args || $branch != proj/openpangu2-flash-910b4 ) ]]; then
        echo "Unexpected source branch for selected optimizations: $branch" >&2
        return 1
    fi
    for repo in src/vllm src/vllm-ascend; do
        [[ "$(git -C "$repo" branch --show-current)" == "$branch" ]]
        git -C "$repo" rev-parse --short HEAD
    done
    if [[ -n $omni_root ]]; then
        "${run[@]}" bash -ec '
            test -d "$1/pta/omni_custom_ops"
            test -r "$1/opp/vendors/omni_custom_transformer/op_api/lib/libcust_opapi.so"
        ' _ "$omni_root" || { echo "Incomplete Omni runtime at $omni_root" >&2; return 1; }
    fi
}
start() {
    mkdir -p logs cache/vllm
    IFS=, read -r -a ids <<< "$cards"
    expected=$(printf '/dev/davinci%s\n' "${ids[@]}" | sort -u)
    [[ $(wc -l <<< "$expected") -eq 4 ]]
    [[ "$("${run[@]}" sh -c 'ls /dev/davinci[0-9]* | sort')" == "$expected" ]]
    for id in "${ids[@]}"; do
        state=$(timeout 10 npu-smi info -i "$id" -t health)
        [[ $(grep -c 'Health .*OK' <<< "$state") -ge 2 ]]
        timeout 10 npu-smi info -i "$id" -t proc-mem | grep -q 'No process in device'
    done
    "${run[@]}" bash -ec '
        test -s "$1/model.safetensors.index.json"
        test -s "$1/quant_model_description.json"
        test -d /project/runtime/vllm
        test -d /project/runtime/vllm_ascend
        test -r /project/src/vllm-ascend/script/serve/verify_cards.py
        python3 -c "import socket,sys
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((sys.argv[1], int(sys.argv[2])))
    sock.listen(1)" 127.0.0.1 "$2"
    ' _ "$model" "$port"
    "${run[@]}" bash -lc 'python3 /project/src/vllm-ascend/script/serve/verify_cards.py'
    # Device verification and runtime setup can take time on this shared host.
    for id in "${ids[@]}"; do
        timeout 10 npu-smi info -i "$id" -t proc-mem | grep -q 'No process in device' || {
            echo "Card $id busy or status unavailable. Startup cancelled." >&2
            exit 1
        }
    done
    docker exec -d -e "ASCEND_VISIBLE_DEVICES=$cards" "$container" bash -lc '
        set -eu
        cd /project
        pidfile=$1
        logfile=$2
        profile=$3
        profiler=$4
        omni_root=$5
        shift 5
        exec >>"$logfile" 2>&1
        date -u
        export PYTHONPATH="/project/runtime:${PYTHONPATH:-}"
        export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1
        export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo HCCL_IF_IP=127.0.0.1
        export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_CACHE_ROOT=/project/cache/vllm
        if [[ $profile == trace ]]; then
            export PYTHONPATH="/project/src/vllm-ascend/script/debug:$PYTHONPATH"
        elif [[ $profile != reference ]]; then
            vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
            test -f "$vendor/op_api/lib/libcust_opapi.so"
            if [[ -n $omni_root ]]; then
                omni="$omni_root/opp/vendors/omni_custom_transformer"
                export PYTHONPATH="$omni_root/pta:$PYTHONPATH"
                export ASCEND_CUSTOM_OPP_PATH="$omni${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
                export LD_LIBRARY_PATH="$omni/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            fi
            export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
            export LD_LIBRARY_PATH="$vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
        fi
        if [[ $profiler == 1 ]]; then mkdir -p /project/logs/npu-profile; fi
        echo "$$" >"$pidfile"
        exec "$@"
    ' _ "$pidfile" "$logfile" "$profile" "$profiler" "$omni_root" "${command[@]}"
    echo "Startup requested. See $root/logs/openpangu-$port.log"
}
case "${1:-}" in
    start) check_sources; start ;;
    health) health ;;
    stop) status stop ;;
    restart) check_sources; status stop; start ;;
    *) echo "Usage: bash openpangu.sh {config|start|health|stop|restart}" >&2; exit 2 ;;
esac
