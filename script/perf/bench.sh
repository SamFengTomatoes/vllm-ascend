#!/usr/bin/env bash
# Unified openPangu performance test: fixed 8K-input dataset, forced 8K output.
# Run inside the project container, against a service started by script/serve/openpangu.sh.
# usage: bash script/perf/bench.sh [concurrency=8] [rounds=1] [port=18082]
# env:   TOKENIZER  TOKEN_SOURCE (usage|tokenizer)  MTP (1|0)  OUT_DIR  MODEL
set -euo pipefail
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
bs=${1:-8}
rounds=${2:-1}
port=${3:-18082}
[[ "$port" =~ ^[1-9][0-9]{3,4}$ && "$port" -le 65535 ]] || { echo "Invalid port: $port" >&2; exit 2; }
[[ "$bs" =~ ^[1-9][0-9]*$ && "$rounds" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid concurrency or rounds" >&2; exit 2; }
tokenizer=${TOKENIZER:-/project/weights/openPangu-2.0-Flash-W4A8-ssz}
model=${MODEL:-openpangu-flash}
out=${OUT_DIR:-/tmp/perfest/results}
token_source=${TOKEN_SOURCE:-usage}
mtp=${MTP:-1}
[[ "$token_source" == usage || "$token_source" == tokenizer ]] || { echo "Invalid TOKEN_SOURCE" >&2; exit 2; }
[[ "$mtp" == 0 || "$mtp" == 1 ]] || { echo "Invalid MTP" >&2; exit 2; }
mtp_flag=()
if [[ "$mtp" == 1 ]]; then
    mtp_flag=(--mtp)
fi
mkdir -p "$out"
prefix="openpangu_in8k_out8k_bs${bs}_r${rounds}_$(date +%Y%m%d-%H%M%S)"

echo "== $(date '+%F %T') concurrency=$bs rounds=$rounds port=$port token_source=$token_source mtp=$mtp"
echo "== results prefix: $out/${prefix}_*"
HF_HUB_OFFLINE=1 python3 "$dir/perfest.py" \
    --concurrency "$bs" \
    --mode continuous_batch \
    --rounds "$rounds" \
    --dataset "$dir/in8k_out8k_200.json" \
    --input-token 8192 \
    --output-token 8192 \
    --tokenizer-path "$tokenizer" \
    --token-source "$token_source" \
    --ip 127.0.0.1 \
    --port "$port" \
    --model "$model" \
    --output-dir "$out" \
    --save-prefix "$prefix" \
    "${mtp_flag[@]}"
echo "== $(date '+%F %T') done: $out/${prefix}_{requests,outputs,summary}.csv"
