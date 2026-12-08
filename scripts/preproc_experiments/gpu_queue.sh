#!/usr/bin/env bash
# Match + compose every arm of each listed AOI once its passes are stitched (stream_<window>.log shows the AOI ended).
# Usage: gpu_queue.sh WINDOW AOI [AOI ...]       Skips runs that already have logs/timing.txt with a compose line.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
window=$1; shift
arms=(${ARMS_OVERRIDE:-vae vae_hvtex hh hh_ia hh_ia_noclahe hh_ia_lee hvtex_ia})
streamed() {  # the AOI's block in the stream log is followed by another block header
  awk -v w="$window" -v a="$1" '$1=="==" && $3==w && $4==a {seen=1; next} seen && $1=="==" {done=1} END {exit !done}' \
    "$EXP/logs/stream_$window.log"
}
for aoi in "$@"; do
  until streamed "$aoi"; do sleep 60; done
  for arm in "${arms[@]}"; do
    run=$window-$aoi-$arm
    grep -q compose "$EXP/runs/$run/logs/timing.txt" 2>/dev/null && continue
    echo "== $(date +%T) $run"
    bash "$here/run_arm.sh" "$run" 4 || echo "FAILED $run"
    tail -3 "$EXP/runs/$run/logs/timing.txt" 2>/dev/null
  done
done
echo "== $(date +%T) DONE"
