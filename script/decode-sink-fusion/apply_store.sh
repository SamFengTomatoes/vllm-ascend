#!/usr/bin/env bash
# Apply / undo the scatter-store change on the git-managed tree the service loads.
# usage: bash apply_store.sh {apply|restore}
set -uo pipefail
REPO=/kvcachepool/part1/openpangu2-flash-910b4/src/vllm-ascend
file=vllm_ascend/ops/openpangu_paged.py
case "${1:?}" in
apply)
    [[ -z "$(git -C "$REPO" status --porcelain)" ]] || { echo "tree not clean, refusing"; exit 1; }
    git -C "$REPO" apply --check /tmp/opencode-opt/scatter-store.patch || { echo "patch does not apply"; exit 1; }
    git -C "$REPO" apply /tmp/opencode-opt/scatter-store.patch
    echo "== applied; git status now:"
    git -C "$REPO" status --porcelain
    grep -c "_store_unique" "$REPO/$file"
    ;;
restore)
    git -C "$REPO" checkout -- "$file"
    find "$REPO/vllm_ascend/ops" -name "openpangu_paged*.pyc" -delete 2>/dev/null
    echo "== restored; git status now (expected: no output):"
    git -C "$REPO" status --porcelain
    echo "HEAD: $(git -C "$REPO" log -1 --format='%h %s')"
    ;;
*) echo "usage: bash apply_store.sh {apply|restore}"; exit 2 ;;
esac
