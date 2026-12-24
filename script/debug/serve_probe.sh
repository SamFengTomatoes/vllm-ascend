#!/usr/bin/env bash
# Host entry point. Reuse the regular launcher and its two device checks.
set -euo pipefail
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export NPUPROFILE=1
exec bash "$base/serve/openpangu.sh" "$@"
