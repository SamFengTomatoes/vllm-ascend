#!/usr/bin/env bash
# A/B decode benchmark for the OpenPangu Flash service. Runs on the Ascend host.
# usage: bash ab_run.sh <tag>   (starts, waits, benchmarks, stops)
set -uo pipefail
P=/kvcachepool/part1/openpangu2-flash-910b4
container=openpangu2-flash-910b4-dev
tag=${1:?tag}
log=$P/logs/ab-$tag.log
cd "$P"
: > "$log"
if ! bash artifacts/openpangu.sh start >> "$log" 2>&1; then
    echo "START FAILED"
    cat "$log"
    exit 1
fi
ready=0
for _ in $(seq 1 75); do
    sleep 20
    if bash artifacts/openpangu.sh health >> "$log" 2>&1; then
        ready=1
        break
    fi
done
if [[ $ready != 1 ]]; then
    echo "SERVICE NOT READY"
    tail -40 /project/logs/openpangu-18082.log 2>/dev/null | cut -c1-240
    bash artifacts/openpangu.sh stop >> "$log" 2>&1
    exit 1
fi
echo "SERVICE READY"
echo "== code versions"
for repo in src/vllm src/vllm-ascend; do
    echo "$repo $(git -C "$repo" rev-parse --short HEAD) dirty=$(git -C "$repo" status --porcelain | wc -l)"
done
docker exec "$container" bash -lc 'PILOT_INPUT=64 PILOT_OUTPUT=256 PILOT_COUNT=16 bash /project/artifacts/bench_pilot.sh' \
    > "$P/logs/ab-$tag-bench.log" 2>&1
echo "bench exit=$?"
grep -E "^(completed|failed|mean_ttft_ms|mean_tpot_ms|p95_tpot_ms|p99_tpot_ms|output_throughput|peak by event time|one batch|fill) " "$P/logs/ab-$tag-bench.log"
dir=$(head -1 "$P/logs/ab-$tag-bench.log")
echo "RESULT_DIR=$dir"
echo "== natural-language greedy completions"
docker cp /tmp/opencode-opt/natural_bench.py "$container":/tmp/natural_bench.py
docker exec "$container" python3 /tmp/natural_bench.py "$tag" > "$P/logs/ab-$tag-natural.log" 2>&1
echo "natural bench exit=$?"
tail -5 "$P/logs/ab-$tag-natural.log" | cut -c1-200
bash artifacts/openpangu.sh stop >> "$log" 2>&1
echo "STOPPED"
