#!/usr/bin/env bash
set -eu
[[ ${1:-} == --full-acceptance ]] || { echo "Use bench_pilot.sh for development. Full run requires --full-acceptance." >&2; exit 2; }
cd /kvcachepool/part1/openpangu2-flash-910b4
export TP=4 PORT=18082 PROFILE=mtp BATCH_TOKENS=2048
file=logs/openpangu-18082.log
pid=$(cat logs/openpangu-18082.pid)
echo "server pid $pid"
for j in $(seq 1 144);do
  if grep -qE "APIServer pid=$pid[)].*Application startup complete" "$file";then break;fi
  if ! docker exec openpangu2-flash-910b4-dev sh -ec 'test -d "/proc/$1"' _ "$pid";then tail -10 "$file"|cut -c1-240;exit 2;fi
  sleep 5
done
bash src/vllm-ascend/script/serve/openpangu.sh health
docker exec openpangu2-flash-910b4-dev ps -p "$pid" -o args= |grep -F -- '--gpu-memory-utilization 0.85' |grep -F -- '--max-num-batched-tokens 2048'
date
f=$(mktemp logs/ctx64-131072.XXXXXX); echo "$f"; docker exec -e ASCEND_VISIBLE_DEVICES=4,5,6,7 openpangu2-flash-910b4-dev python3 -u /project/src/vllm-ascend/script/debug/probe_context.py --total 131072 >"$f" 2>&1 || { tail -9 "$f"|cut -c1-220; exit 1; };tail -2 "$f"
date
wc -l "$file"
bash src/vllm-ascend/script/debug/run_bs8_full.sh 64
date
