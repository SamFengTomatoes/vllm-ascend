#!/usr/bin/env bash
# Called by affinity_ab.sh on the host. Use the exact container ID from the snapshot.
set -euo pipefail
: "${AFFINITY_CONTAINER:?Missing snapshot container}"
: "${AFFINITY_LEG:?Missing leg}"
: "${PORT:?Set the container-local service port}"
: "${AFFINITY_RESULTS:?Set a new container results root}"
: "${CONTAINER_REPO:?Set the absolute debug checkout path in the container}"
[[ "$(docker inspect --format '{{.HostConfig.NetworkMode}}' "$AFFINITY_CONTAINER")" = none ]] || {
    echo 'Use a dedicated offline container for cache-reset experiments' >&2
    exit 2
}
exec docker exec -e AFFINITY_LEG -e AFFINITY_RESULTS -e PORT -e CONTAINER_REPO \
    -e PREPARED="${PREPARED:-/prepared}" -e AFFINITY_PROFILE="${AFFINITY_PROFILE:-0}" \
    -e MODEL_DIR="${MODEL_DIR:-/project/weights/openPangu-2.0-Flash-W4A8-ssz}" \
    -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=3 "$AFFINITY_CONTAINER" \
    python3 -Bu "$CONTAINER_REPO/script/debug/overnight/gap_bench.py"
