#!/usr/bin/env bash
# GPU queue in priority order: summer (aug) runs first, January runs fill the GPU while summer AOIs are still being
# stitched. A run is ready when its AOI's block in logs/stream_<window>.log is followed by another block header.
# Usage: prio_queue.sh       Log: logs/prio_queue.log. Done = logs/timing.txt has a compose line.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
tier_a="vae hh_ia hh_ia_ml hhhv_snr vae_hvtex"          # summer quick look first, all three AOIs
tier_b="hh hh_ia_noclahe hh_ia_lee hvtex_ia"
winter_arms="vae vae_hvtex hh hh_ia hh_ia_noclahe hh_ia_lee hvtex_ia"
summer_aois="R2-north-greenland-pack P1-fram P4-nansen-barents"
jobs=()
for tier in "$tier_a" "$tier_b"; do for aoi in $summer_aois; do for arm in $tier; do jobs+=("aug $aoi $arm"); done; done; done
for aoi in R2-north-greenland-pack P4-nansen-barents P1-fram P3-beaufort-pack R1-pacific-pack P2-beaufort-shear; do
  for arm in $winter_arms; do jobs+=("jan $aoi $arm"); done; done
streamed() {
  awk -v w="$1" -v a="$2" '$1=="==" && $3==w && $4==a {seen=1; next} seen && $1=="==" {done=1} END {exit !done}' \
    "$EXP/logs/stream_$1.log" 2>/dev/null
}
while true; do
  next=""; left=0
  for job in "${jobs[@]}"; do
    read -r window aoi arm <<< "$job"
    grep -q compose "$EXP/runs/$window-$aoi-$arm/logs/timing.txt" 2>/dev/null && continue
    left=$((left + 1))
    # started by another queue in the last 40 min and not finished: leave it alone
    [[ -n $(find "$EXP/runs/$window-$aoi-$arm/logs/start.txt" -mmin -40 2>/dev/null) ]] && continue
    if streamed "$window" "$aoi"; then next=$job; break; fi
  done
  [[ $left -eq 0 ]] && break
  if [[ -z $next ]]; then sleep 60; continue; fi
  while pgrep -f "limosat pairs" > /dev/null; do sleep 20; done    # a run started by an earlier queue
  read -r window aoi arm <<< "$next"
  echo "== $(date +%T) $window-$aoi-$arm"
  bash "$here/run_arm.sh" "$window-$aoi-$arm" 4 || { echo "FAILED $window-$aoi-$arm"; mkdir -p "$EXP/runs/$window-$aoi-$arm/logs"; echo "compose FAILED" >> "$EXP/runs/$window-$aoi-$arm/logs/timing.txt"; }
  tail -3 "$EXP/runs/$window-$aoi-$arm/logs/timing.txt" 2>/dev/null
done
echo "== $(date +%T) DONE"
