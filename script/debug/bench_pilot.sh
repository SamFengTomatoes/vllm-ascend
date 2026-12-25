#!/usr/bin/env bash
# BS8 fixed-length synthetic workloads. Only 64 x 8192/8192 is a full run.
set -euo pipefail
cd /project
export PYTHONPATH="/project/runtime:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
model=/project/weights/openPangu-2.0-Flash-W4A8-ssz
port=${PORT:-18082}
[[ $port =~ ^[1-9][0-9]{3,4}$ && $port -le 65535 ]] || exit 2
input_len=${PILOT_INPUT:-64}
[[ "$input_len" == 64 || "$input_len" == 8192 ]] || exit 2
out=${PILOT_OUTPUT:-8}
count=${PILOT_COUNT:-8}
[[ "$out" =~ ^(8|128|256|8192)$ && "$count" =~ ^(8|16|64)$ ]] || exit 2
warmup=(--num-warmups 1)
if [[ "$out" == 8192 ]]; then
    [[ "$input_len" == 8192 && "$count" != 8 ]] || exit 2
    python3 /project/src/vllm-ascend/script/debug/probe_api.py > /dev/null
    warmup=(--num-warmups 0 --ready-check-timeout-sec 0)
fi
url=http://127.0.0.1:$port
dir=$(mktemp -d /project/logs/bs8-pilot.XXXXXX)
echo "$dir"
curl -fsS "$url/metrics" > "$dir/before"
awk '/^vllm:num_requests_running[{]/ {running++; if ($2!=0) exit 1}
     /^vllm:num_requests_waiting[{]/ {waiting++; if ($2!=0) exit 1}
     END {if (!running || running != waiting) exit 1}' "$dir/before"
for repo in src/vllm src/vllm-ascend; do git -C "$repo" rev-parse HEAD; done > "$dir/versions"
sha256sum "$model"/{model.safetensors.index.json,quant_model_description.json,tokenizer.json} >> "$dir/versions"
(
    while true; do
        date +%s.%N
        curl -fsS --max-time 5 "$url/metrics" | grep -E '^vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|prompt_tokens_total|generation_tokens_total|prefix_cache_hits_total|request_prompt_tokens_sum|request_generation_tokens_sum|spec_decode_num_)'
        sleep 0.25
    done
) > "$dir/window" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
set -x
vllm bench serve --backend openai --base-url "$url" --endpoint /v1/completions \
  --model "$model" --served-model-name openpangu-flash --tokenizer "$model" --trust-remote-code \
  --dataset-name random --seed 20261224 --random-input-len "$input_len" --random-output-len "$out" \
  --random-prefix-len 0 --random-range-ratio 0 --temperature 0 --ignore-eos \
  --request-rate inf --max-concurrency 8 --num-prompts "$count" "${warmup[@]}" \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 95,99 \
  --save-result --save-detailed --result-dir "$dir" --result-filename pilot.json \
  > "$dir/bench.log" 2>&1
set +x
curl -fsS "$url/metrics" > "$dir/after"
sha256sum "$dir/pilot.json"
python3 - "$dir/pilot.json" "$input_len" "$out" "$count" <<'PY'
import json
import sys
with open(sys.argv[1]) as f:
    data = json.load(f)
for key in ("completed","failed","max_concurrent_requests","mean_ttft_ms","p95_ttft_ms","p99_ttft_ms","mean_tpot_ms","p95_tpot_ms","p99_tpot_ms","output_throughput","input_lens","output_lens"):
    print(key, data.get(key))
count = int(sys.argv[4])
assert data["completed"] == count and data["failed"] == 0
events = []
for start,latency in zip(data["start_times"],data["latencies"],strict=True):
    events.extend([(start,1),(start+latency,-1)])
running=peak=0
for _,delta in sorted(events):
    running+=delta
    peak=max(peak,running)
print("peak by event time",peak)
assert peak==8
if count > 8:
    print("fill / first refill / last dispatch (s)", *(data["start_times"][i]-data["start_times"][0] for i in (7,8,-1)))
else:
    print("one batch, no refill")
assert len(data["generated_texts"]) == count
assert data["input_lens"] == [int(sys.argv[2])] * count and data["output_lens"] == [int(sys.argv[3])] * count
PY
