#!/usr/bin/env bash
# Run inside the project container. No arguments that shorten input/output.
set -euo pipefail
cd /project
export PYTHONPATH="/project/runtime:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
p="$dir/accept_8k.py"
mode=${1:?prepare RAW_DIR | dev DATA_DIR | formal DATA_DIR}
data=${2:?Supply an independent dataset directory}
port=${PORT:-18082}
[[ "$port" =~ ^[0-9]{4,5}$ && "$port" -le 65535 ]]
case "$mode" in
  prepare) exec python3 "$p" prepare "$data" "$data/prepared" ;;
  dev) count=16 ;;
  formal) count=64 ;;
  *) exit 2 ;;
esac
out=$(mktemp -d "/project/logs/novel-$mode.XXXXXX")
echo "$out"
finish() {
    rc=$?
    trap - EXIT
    set +e
    if [[ -n ${monitor:-} ]]; then
        kill "$monitor" 2>/dev/null
        wait "$monitor" 2>/dev/null
    fi
    if [[ -s "$out/summary.json" ]]; then
        python3 "$dir/audit_bs8_timing.py" "$out" > "$out/engine_times.txt" 2>"$out/engine_times.err" || echo "Inspect engine_times.err"
    fi
    python3 "$dir/record_8k.py" "$out" || { echo "History import failed for $out" >&2; exit 2; }
    exit "$rc"
}
trap finish EXIT
printf '%s\n' "${ASCEND_VISIBLE_DEVICES:-}" > "$out/devices.txt"
printf '%s\n' "${EXPERIMENT_NOTE:-}" > "$out/experiment.txt"
url=http://127.0.0.1:$port
pid=$(cat "logs/openpangu-$port.pid")
[[ "$pid" =~ ^[1-9][0-9]*$ ]]
tr '\0' ' ' < "/proc/$pid/cmdline" > "$out/launch"
for option in 'vllm serve' '--max-model-len 131072' '--max-num-seqs 8' '--gpu-memory-utilization 0.85' \
              '--port '"$port" '--quantization ascend' '"num_speculative_tokens":3' '[4,8,16,32]' \
              '--enable-expert-parallel' 'FULL_DECODE_ONLY' '--enable-chunked-prefill' 'openpangu-flash'; do
    grep -Fq -- "$option" "$out/launch" || { echo "Mismatch: $option"; exit 2; }
done
# Accept either explicit mode, never a fallback to an unspecified default.
if [[ $(tr ' ' '\n' < "$out/launch" | grep -Ec '^--(no-)?async-scheduling$') != 1 ]]; then exit 2; fi
if grep -Eq -- '--profiler-config|--enforce-eager' "$out/launch"; then exit 2; fi
for repo in src/vllm src/vllm-ascend; do git -C "$repo" rev-parse HEAD; done > "$out/versions"
if grep -q 'openpangu_fuse_sink.*true' "$out/launch"; then
    # Resolve the source selected by the service, not the old experimental branch.
    src=$(readlink -f runtime/vllm_ascend/ops/openpangu_paged.py)
    [[ "$src" == /project/src/vllm-ascend/vllm_ascend/ops/openpangu_paged.py ]]
    git -C "$(dirname "$src")" rev-parse HEAD >> "$out/versions"
    grep -F 'OpenPangu sink path=' "logs/openpangu-$port.log" > "$out/sink_paths.txt" || true
fi
vllm --version >> "$out/versions" 2>&1
sha256sum "$p" "$dir/run_8k.sh" "$data"/{manifest.json,requests.jsonl,warmup.json} > "$out/checksums"
python3 "$p" validate "$data" "$out"
curl -fsS --max-time 10 "$url/health"
idle() {
    curl -fsS --max-time 10 "$url/metrics" > "$1"
    awk '/^vllm:num_requests_running[{]/ {n++; if ($2!=0) exit 1}
         /^vllm:num_requests_waiting[{]/ {m++; if ($2!=0) exit 1}
         END {if (!n || n!=m) exit 1}' "$1"
}
idle "$out/prewarm"
python3 - "$data" "$url" "$out" <<'PY'
import json, sys
from pathlib import Path
from urllib.request import Request, urlopen
data,url,out = sys.argv[1:]
prompt = json.loads((Path(data)/"warmup.json").read_text())["prompt"]
body = dict(model="openpangu-flash", prompt=prompt, add_special_tokens=False,
            max_tokens=8, temperature=0, ignore_eos=True)
req = Request(url+"/v1/completions", json.dumps(body).encode(), {"Content-Type":"application/json"})
with urlopen(req, timeout=300) as response:
    payload = json.load(response)
(Path(out)/"warmup.json").write_text(json.dumps(payload, ensure_ascii=False))
if payload["usage"]["prompt_tokens"] != 8192 or payload["usage"]["completion_tokens"] != 8:
    raise SystemExit("warmup usage mismatch")
PY
idle "$out/before"
(
    while true; do
        date +%s.%N
        curl -fsS --max-time 5 "$url/metrics" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total|prefix_cache_(queries|hits)_total|num_preemptions_total|spec_decode_num_)' || echo missing
        sleep 0.25
    done
) > "$out/window" &
monitor=$!
rc=0
python3 -u "$p" bench "$data" "$out" --count "$count" --port "$port" > "$out/bench.log" 2>&1 || rc=$?
idle "$out/after"
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
monitor=
if (( rc != 0 )); then tail -20 "$out/bench.log"; exit "$rc"; fi
sha256sum "$out"/{pilot.json,responses.jsonl,window} >> "$out/checksums"
python3 "$p" audit "$data" "$out" --count "$count"
