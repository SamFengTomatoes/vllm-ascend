#!/usr/bin/env bash
# Linux host. The command after -- is invoked once per leg; must run synchronously.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# -lt 14 || ${13:-} != -- ]]; then
    echo "usage: bash $0 NEW_DIR CONTAINER CORE TP0 TP1 TP2 TP3 CORE_MASK MASK0 MASK1 MASK2 MASK3 -- COMMAND [ARGS...]" >&2
    exit 2
fi
mkdir "$1"
out=$(realpath "$1")
cid=$(docker inspect --type container --format '{{.Id}}' "$2")
[[ "$cid" =~ ^[0-9a-f]{64}$ ]]
exec 9>>"$HOME/.affinity-$cid.lock"
flock -n 9
live() { python3 -B "$here/affinity_live.py" "$@" --state "$out/state.json"; }
live snapshot --container "$cid" --pids "${@:3:5}" --cpus "${@:8:5}" > "$out/snapshot.json"
shift 13
restore() {
    live restore > "$out/restore.json" && live verify --expect original > "$out/restored.json"
}
trap 'restore || { echo "Restore failed, inspect $out/state.json" >&2; exit 1; }' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
export AFFINITY_CONTAINER="$cid"
for leg in A1 B1 B2 A2; do
    if [[ $leg = B1 ]]; then live apply > "$out/apply.json"; fi
    if [[ $leg = A2 ]]; then restore; fi
    expected=original
    if [[ $leg = B* ]]; then expected=bound; fi
    live verify --expect "$expected" > "$out/$leg.before.json"
    export AFFINITY_LEG="$leg"
    date +%s%N > "$out/$leg.left"
    "$@" > "$out/$leg.log" 2>&1
    date +%s%N > "$out/$leg.right"
    live verify --expect "$expected" > "$out/$leg.after.json"
    echo "$leg verified"
done
trap - EXIT
