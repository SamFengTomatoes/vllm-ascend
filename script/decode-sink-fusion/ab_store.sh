#!/usr/bin/env bash
# Wait for physical cards 0-3 to be idle, then run the prefill TTFT A-B of the
# scatter-store change there, in a container created for this purpose.
# usage: bash ab_store.sh [max_wait_minutes]
set -uo pipefail
P=/kvcachepool/part1/openpangu2-flash-910b4
NEW=openpangu2-flash-910b4-c0123
wait_min=${1:-60}
REPO=$P/src/vllm-ascend

free() { for i in 0 1 2 3; do timeout 10 npu-smi info -i "$i" -t proc-mem 2>&1 | grep -q 'No process in device' || return 1; done; }

echo "== $(date -u +%H:%M:%S) waiting for cards 0-3 to stay idle (up to ${wait_min} min)"
stable=0
for ((t = 0; t < wait_min * 60; t += 15)); do
    if free; then stable=$((stable + 1)); else stable=0; fi
    ((stable >= 3)) && break
    sleep 15
done
((stable >= 3)) || { echo "CARDS NOT IDLE after ${wait_min} min"; exit 1; }
echo "== $(date -u +%H:%M:%S) cards 0-3 idle"

if docker inspect "$NEW" >/dev/null 2>&1; then docker rm -f "$NEW" >/dev/null 2>&1; fi
# Create the test container only when it can really use all four cards: another
# job may hold them, or the cards may not be assignable to a new container yet.
seen=0
for ((a = 0; a < 90; a++)); do
    for ((t = 0; t < 60 * 60; t += 15)); do if free; then break; fi; sleep 15; done
    free || continue
    docker rm -f "$NEW" >/dev/null 2>&1
    docker run -d --name "$NEW" --runtime=ascend --network none --shm-size 16g \
        --device /dev/davinci0 --device /dev/davinci1 --device /dev/davinci2 --device /dev/davinci3 \
        --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v "$P":/project \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        --entrypoint /bin/bash 4c3a46837530 -c "exec sleep infinity" >/dev/null 2>&1
    sleep 3
    seen=$(docker exec "$NEW" python3 -c "import torch, torch_npu; print(torch.npu.device_count())" 2>/dev/null | tail -1)
    [[ "$seen" == "4" ]] && break
    echo "== $(date -u +%H:%M:%S) test container sees ${seen:-0} of 4 cards; another job may hold them, retrying in 60 s"
    docker rm -f "$NEW" >/dev/null 2>&1
    sleep 60
done
[[ "$seen" == "4" ]] || { echo "CARDS 0-3 NOT USABLE after 90 attempts"; exit 1; }
echo "== $(date -u +%H:%M:%S) test container sees 4 cards: $(docker exec "$NEW" sh -c 'ls /dev/davinci[0-9]* | sort' | tr '\n' ' ')"

restore() { bash /tmp/opencode-opt/apply_store.sh restore 2>&1 | tail -3; }
for round in 1 2; do
    for variant in base store; do
        if [[ $variant == store ]]; then
            bash /tmp/opencode-opt/apply_store.sh apply 2>&1 | tail -4 || { echo "APPLY FAILED"; restore; docker rm -f "$NEW" >/dev/null 2>&1; exit 1; }
        fi
        echo "######## $variant round $round  $(date -u +%H:%M:%S)"
        free || echo "WARNING: a card became busy before the start"
        CONTAINER=$NEW CARDS=0,1,2,3 bash /tmp/opencode-opt/ab_run2.sh "$variant-${TAG:-pf}$round" 2>&1 | tail -9
        [[ $variant == store ]] && restore
    done
done
docker rm -f "$NEW" >/dev/null 2>&1 && echo "container removed"
echo "src tree dirty files: $(git -C "$REPO" status --porcelain | wc -l)"
echo "== $(date -u +%H:%M:%S) done"
