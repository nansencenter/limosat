#!/usr/bin/env bash
# Summer GPU queue with disk control (Vega Home quota): tier A arms for all summer AOIs, then tier B. Each run is
# compacted right after it finishes (compact_run.py). A run is ready once its AOI is streamed (logs/stream_aug.log).
# Stops on the first failure instead of cascading. Log: logs/summer_queue.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
tier_a="vae hh_ia hh_ia_ml hhhv_snr vae_hvtex"
tier_b="hh hh_ia_noclahe hh_ia_lee hvtex_ia"
aois="R2-north-greenland-pack P1-fram P4-nansen-barents"
jobs=()
for tier in "$tier_a" "$tier_b"; do for aoi in $aois; do for arm in $tier; do jobs+=("$aoi $arm"); done; done; done
streamed() {
  awk -v a="$1" '$1=="==" && $3=="aug" && $4==a {seen=1; next} seen && $1=="==" {done=1} END {exit !done}' \
    "$EXP/logs/stream_aug.log" 2>/dev/null
}
while true; do
  next=""; left=0
  for job in "${jobs[@]}"; do
    read -r aoi arm <<< "$job"
    grep -q "^compose [0-9]" "$EXP/runs/aug-$aoi-$arm/logs/timing.txt" 2>/dev/null && continue
    left=$((left + 1))
    if streamed "$aoi"; then next=$job; break; fi
  done
  [[ $left -eq 0 ]] && break
  if [[ -z $next ]]; then sleep 60; continue; fi
  read -r aoi arm <<< "$next"
  run=aug-$aoi-$arm
  echo "== $(date +%T) $run"
  if ! bash "$here/run_arm.sh" "$run" 4; then echo "FAILED $run - queue stopped"; exit 1; fi
  "$LIMOSAT_PY" "$here/compact_run.py" "$run"
  tail -2 "$EXP/runs/$run/logs/timing.txt"
done
echo "== $(date +%T) DONE"
