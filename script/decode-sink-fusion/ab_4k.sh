#!/usr/bin/env bash
# Prefill TTFT A-B with max-num-batched-tokens=4096 on physical cards 0-3.
# Pauses four idle containers so a new container can use the cards, restores them at the end.
set -uo pipefail
idle=(wqy-vllm-ascend-v0.27.1rc1 q35-qbmm-model-ab-20261109 wh-qwen38-static-ab-latest-20261112 qwen-adn-extreme-model03-r017)
started=()
for c in "${idle[@]}"; do
    n=$(docker top "$c" -o args 2>/dev/null | tail -n +2 | grep -v -c -E "sleep infinity|<defunct>")
    if [[ "$n" == "0" ]] && docker stop -t 5 "$c" >/dev/null 2>&1; then started+=("$c"); else echo "left running: $c ($n working process(es))"; fi
done
echo "paused idle containers: ${started[*]}"
restore_containers() { for c in "${started[@]}"; do docker start "$c" >/dev/null 2>&1 && echo "restarted: $c"; done; }
OPENPANGU_SH=/tmp/opencode-opt/openpangu-4k.sh BATCH_TOKENS=4096 TAG=pf4k bash /tmp/opencode-opt/ab_store.sh 60 2>&1
restore_containers
