#!/usr/bin/env bash
# Inside the matching, isolated build image. Never pip install globally.
set -euo pipefail
umask 077
: "${OMNI_SRC:?Set OMNI_SRC to the local omni-ops git checkout}"
: "${OMNI_RUNTIME:?Set OMNI_RUNTIME to a new absolute directory}"
[[ "$OMNI_RUNTIME" = /* && "$OMNI_RUNTIME" != *:* && "$OMNI_RUNTIME" != *" "* ]]
rev=de01d9bec2bb345296da84443dd8d79b4793bced
git -C "$OMNI_SRC" cat-file -e "$rev^{commit}"
mkdir "$OMNI_RUNTIME"
root=$OMNI_RUNTIME
mkdir "$root"/{src,tmp,opp,pta}
git -C "$OMNI_SRC" archive "$rev" inference/ascendc LICENSE | tar -xf - -C "$root/src"
cd "$root/src/inference/ascendc"
export TMPDIR="$root/tmp" OPS_CPU_NUMBER="${OPS_CPU_NUMBER:-6}" MAX_JOBS="${MAX_JOBS:-3}" OMP_NUM_THREADS=1
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH:-}"
json="${NLOHMANN_DIR:-/usr/local/Ascend/cann-9.2.1/python/site-packages/pypto/lib/framework/3rd/include/nlohmann}"
if [[ ! -e third_party/json/include/nlohmann ]]; then
    test -f "$json/json.hpp" || { echo 'Set NLOHMANN_DIR to the directory containing json.hpp' >&2; exit 1; }
    mkdir -p third_party/json/include
    ln -s "$(realpath "$json")" third_party/json/include/nlohmann
fi
ops='ai_infra_sparse_flash_attention_pioneer;ai_infra_fused_infer_attention_sink;ai_infra_fused_infer_attention_sink_metadata;ai_infra_mega_mhc;ai_infra_fused_causal_conv1d'
bash build.sh -c ascend910b -n "$ops" 2>&1 | tee "$root/opp.log"
shopt -s nullglob
packages=(output/CANN-omni_custom_ops*.run)
if (( ${#packages[@]} == 0 )); then packages=(build/CANN-omni_custom_ops*.run); fi
test "${#packages[@]}" = 1
bash "${packages[0]}" --quiet --install-path="$root/opp"
test -f "$root/opp/vendors/omni_custom_transformer/op_api/lib/libcust_opapi.so"
cd torch_ops_extension
python3 setup.py build bdist_wheel 2>&1 | tee "$root/pta.log"
wheels=(dist/*.whl)
test "${#wheels[@]}" = 1
python3 -m zipfile -e "${wheels[0]}" "$root/pta"
cd "$root"
test -f pta/omni_custom_ops/__init__.py
find pta opp -type f -print0 | sort -z | xargs -0 sha256sum > manifest.sha256
sha256sum manifest.sha256
