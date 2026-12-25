#!/usr/bin/env bash
# Apply / undo the sink-fusion change on the git-managed tree the service loads
# (runtime/ is a tree of symlinks into src/). usage: bash apply_fused.sh {apply|restore}
set -uo pipefail
P=/kvcachepool/part1/openpangu2-flash-910b4
REPO=$P/src/vllm-ascend
files=(vllm_ascend/ops/openpangu_paged.py vllm_ascend/ascend_config.py vllm_ascend/utils.py)
new=vllm_ascend/ops/triton/openpangu_sink.py
case "${1:?}" in
apply)
    [[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo "tree not clean, refusing"; exit 1; }
    git -C "$REPO" apply --check /tmp/opencode-opt/sink-fusion.patch || { echo "patch does not apply"; exit 1; }
    git -C "$REPO" apply /tmp/opencode-opt/sink-fusion.patch
    cp /tmp/opencode-opt/openpangu_sink.py "$REPO/$new"
    echo "== applied; git status now:"
    git -C "$REPO" status --porcelain
    grep -c "sink_projection" "$REPO/vllm_ascend/ops/openpangu_paged.py"
    ;;
restore)
    git -C "$REPO" checkout -- "${files[@]}"
    rm -f "$REPO/$new"
    find "$REPO/vllm_ascend/ops" -name "openpangu_sink*.pyc" -delete 2>/dev/null
    echo "== restored; git status now (expected: no output):"
    git -C "$REPO" status --porcelain
    echo "HEAD: $(git -C "$REPO" log -1 --format='%h %s')"
    ;;
*) echo "usage: bash apply_fused.sh {apply|restore}"; exit 2 ;;
esac
