#!/usr/bin/env bash
# Prefill / TTFT A-B for the OpenPangu Flash service on cards 0-3.
# usage: [SPECS="8192:8:16 64:256:16"] bash ab_run2.sh <tag>     (input:output:count per spec)
set -uo pipefail
P=/kvcachepool/part1/openpangu2-flash-910b4
container=${CONTAINER:-openpangu2-flash-910b4-dev}
tag=${1:?tag}
export CARDS=${CARDS:-0,1,2,3}
specs=${SPECS:-"8192:8:16"}
launcher=${OPENPANGU_SH:-artifacts/openpangu.sh}
export BATCH_TOKENS=${BATCH_TOKENS:-512}
log=$P/logs/ab2-$tag.log
: > "$log"
cd "$P"
if ! bash "$launcher" start >> "$log" 2>&1; then
    echo "START FAILED"
    tail -20 "$log" | cut -c1-200
    exit 1
fi
ready=0
for _ in $(seq 1 75); do
    sleep 20
    if bash "$launcher" health >> "$log" 2>&1; then
        ready=1
        break
    fi
done
if [[ $ready != 1 ]]; then
    echo "SERVICE NOT READY"
    tail -30 /project/logs/openpangu-18082.log 2>/dev/null | cut -c1-200
    bash "$launcher" stop >> "$log" 2>&1
    exit 1
fi
echo "SERVICE READY cards=$CARDS max_num_batched_tokens=$BATCH_TOKENS"
for repo in src/vllm src/vllm-ascend; do
    echo "$repo $(git -C "$repo" rev-parse --short HEAD) dirty=$(git -C "$repo" status --porcelain | wc -l)"
done
for spec in $specs; do
    IFS=: read -r i o c <<< "$spec"
    out=$P/logs/ab2-$tag-$i-$o-$c.log
    docker exec "$container" bash -lc "PILOT_INPUT=$i PILOT_OUTPUT=$o PILOT_COUNT=$c bash /project/artifacts/bench_pilot.sh" > "$out" 2>&1
    echo "== spec input=$i output=$o count=$c exit=$?"
    grep -E "^(completed|failed|mean_ttft_ms|p95_ttft_ms|p99_ttft_ms|mean_tpot_ms|output_throughput) " "$out"
    echo "RESULT_DIR=$(head -1 "$out")"
done
bash "$launcher" stop >> "$log" 2>&1
echo "STOPPED"
