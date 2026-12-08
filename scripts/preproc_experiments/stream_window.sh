#!/usr/bin/env bash
# Make and stitch every arm for the listed AOIs of one window, one AOI after another (CPU only).
# Usage: stream_window.sh WINDOW AOI [AOI ...]     Log: $EXP/logs/stream_<window>.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
window=$1; shift
for aoi in "$@"; do
  echo "== $(date +%T) $window $aoi"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" "$window" "$aoi" --workers 16 || echo "FAILED $aoi"
  du -sh "$EXP/passes/$window/$aoi" 2>/dev/null
done
echo "== $(date +%T) DONE"
