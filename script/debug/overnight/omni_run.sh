#!/usr/bin/env bash
# Run inside a dedicated NPU container with the intended physical card mapped to logical 0.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
case "${1:-}" in
    fia|pioneer|other_conv|other_mhc|check) mode=$1 ;;
    *) echo 'usage: bash omni_run.sh check | {fia|pioneer|other_conv|other_mhc} NEW.json' >&2; exit 2 ;;
esac
: "${OMNI_RUNTIME:?Path containing pta/, opp/ and manifest.sha256}"
: "${ASCEND_VENDOR:?Path to the baseline custom_transformer directory}"
root=$(realpath "$OMNI_RUNTIME")
vendor=$(realpath "$ASCEND_VENDOR")
omni="$root/opp/vendors/omni_custom_transformer"
for v in "$vendor" "$omni"; do test -f "$v/op_api/lib/libcust_opapi.so"; done
test -f "$root/pta/omni_custom_ops/__init__.py"
(cd "$root" && sha256sum --quiet -c manifest.sha256)
export PYTHONPATH="$root/pta:$here${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$vendor:$omni${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib:$omni/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
if [[ "$mode" = check ]]; then
    python3 -B - <<'PY'
from pathlib import Path
import torch
import torch_npu
import omni_custom_ops
import vllm_ascend.vllm_ascend_C
print("Torch", torch.__version__, "NPU", torch_npu.__version__, Path(omni_custom_ops.__file__).resolve())
for name in ("npu_ai_infra_mega_mhc", "npu_ai_infra_fused_causal_conv1d",
             "npu_ai_infra_sparse_flash_attention_pioneer", "npu_fused_infer_attention_sink",
             "_npu_fused_infer_attention_sink_metadata"):
    print(getattr(torch.ops.custom, name).default._schema)
for name in ("npu_sparse_flash_attention", "npu_hc_post", "npu_hc_pre_v2"):
    print(getattr(torch.ops._C_ascend, name).default._schema)
PY
    exit
fi
test "$#" = 2 && test ! -e "$2" || { echo 'Supply a new output path' >&2; exit 2; }
[[ "${OMNI_LOGICAL_DEVICE:-}" == 0 ]] || { echo 'Verify mapping before setting OMNI_LOGICAL_DEVICE=0' >&2; exit 2; }
args=()
if [[ "$mode" = fia || "$mode" = pioneer ]]; then
    args+=(--sink-source "${SINK_SOURCE:-$here/../../../vllm_ascend/ops/triton/openpangu_sink.py}")
fi
exec python3 -Bu "$here/omni_$mode.py" --npu 0 "${args[@]}" -o "$2"
