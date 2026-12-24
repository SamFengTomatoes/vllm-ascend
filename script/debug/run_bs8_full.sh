#!/usr/bin/env bash
# Development baseline on the approved host, internal API, synthetic prompts.
set -euo pipefail
cd /kvcachepool/part1/openpangu2-flash-910b4
container=openpangu2-flash-910b4-dev
run=(docker exec -e ASCEND_VISIBLE_DEVICES=4,5,6,7 "$container")
test "$("${run[@]}" sh -c 'ls /dev/davinci[0-9]*' | xargs)" = "/dev/davinci4 /dev/davinci5 /dev/davinci6 /dev/davinci7"
n=${1:?Specify the full-length count explicitly. Use bench_pilot.sh for development}
[[ "$n" == 16 || "$n" == 64 ]] || exit 2
dir=$(mktemp -d logs/full-bs8.XXXXXX)
echo "$dir"
for repo in src/vllm src/vllm-ascend; do
    test "$(git -C "$repo" branch --show-current)" = proj/openpangu2-flash-910b4
    git -C "$repo" rev-parse HEAD
done > "$dir/commits"
"${run[@]}" curl -fsS http://127.0.0.1:18082/health
"${run[@]}" sh -ec 'ps -eo args|grep "^.*[/]vllm serve /project/weights/openPangu-2.0-Flash-W4A8-ssz --host 127.0.0.1 --port 18082 "' > "$dir/launch"
grep -q 'FULL_DECODE_ONLY' "$dir/launch"
if grep -q -- '--profiler-config' "$dir/launch"; then
    echo "Stop the profiling instance before full benchmarking." >&2
    exit 2
fi
grep -q 'num_speculative_tokens.*3' "$dir/launch"
for id in 4 5 6 7; do
    state=$(timeout 8 npu-smi info -i "$id" -t health)
    [[ $(grep -c 'Health .*OK' <<< "$state") -ge 2 ]]
done
sha256sum src/vllm-ascend/script/debug/{bench_pilot.sh,run_bs8_full.sh} > "$dir/scripts"
if [[ "$n" == 64 ]]; then
    grep -q 'tensor-parallel-size 4' "$dir/launch"
    grep -q 'max-model-len 131072' "$dir/launch"
    grep -q 'enable-expert-parallel' "$dir/launch"
    test "$(wc -l < logs/requests64.jsonl)" -eq 64
    cp logs/requests64.jsonl "$dir/requests.jsonl"
    sha256sum "$dir/requests.jsonl" >> "$dir/scripts"
fi
sample_owners() {
    local pids stamp id current pid
    pids=$(docker top "$container" -eo pid | awk 'NR>1 {print $1}')
    stamp=$(date +%s)
    for id in 4 5 6 7; do
        current=$(timeout 10 npu-smi info -t proc-mem -i "$id" | sed -n 's/.*Process id:\([0-9]*\).*/\1/p')
        if [[ -z "$current" ]]; then echo "$stamp $id unknown"; return 1; fi
        for pid in $current; do
            if grep -qx "$pid" <<< "$pids"; then
                echo "$stamp $id $pid project"
            else
                echo "$stamp $id $pid external"
                return 1
            fi
        done
    done
}
sample_owners > "$dir/owners" || { cat "$dir/owners"; exit 1; }
(
    tick=0
    while true; do
        for id in 4 5 6 7; do
            timeout 8 npu-smi info -t usages -i "$id" | awk -v t="$(date +%s)" -v dev="$id" '
            /HBM Usage Rate/ {mem=$NF}
            /Aicore Usage Rate/ {print t,dev,mem,$NF}' || echo "missing $id" >&2
        done
        tick=$((tick + 1))
        if (( tick % 5 == 0 )); then
            sample_owners >> "$dir/owners" || echo "check owners" >&2
        fi
        sleep 5
    done
) > "$dir/hbm" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
docker exec -e ASCEND_VISIBLE_DEVICES=4,5,6,7 -e PILOT_COUNT="$n" -e PILOT_INPUT=8192 -e PILOT_OUTPUT=8192 "$container" bash -lc 'bash /project/src/vllm-ascend/script/debug/bench_pilot.sh' > "$dir/results" 2>&1 || { tail -8 "$dir/results"; exit 1; }
grep -E '^(mean_|p95_|p99_|completed|failed|peak|output_throughput|fill )' "$dir/results"
awk '{if($3>m[$2])m[$2]=$3}END{for(id in m) print "sampled HBM %",id,m[id]}' "$dir/hbm"
