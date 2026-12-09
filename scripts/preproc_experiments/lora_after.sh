#!/usr/bin/env bash
# lora_v2 test runs, queued after overnight_v2.sh (its clone() did not create logs/, so the first attempt failed).
# Log: $EXP/logs/lora_after.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here
say() { echo "== $(date +%T) $*"; }
until grep -q "V2 DONE" "$EXP/logs/overnight_v2.log"; do sleep 120; done
for w in jul oct; do
  for aoi in R2-north-greenland-pack P1-fram P4-nansen-barents; do
    run=$w-$aoi-lora_v2; mkdir -p "$EXP/runs/$run/logs"
    say "GPU $run"
    if timeout 3h bash "$here/run_arm.sh" "$run" 4; then
      "$LIMOSAT_PY" "$here/compact_run.py" "$run" > /dev/null 2>&1; tail -n 1 "$EXP/runs/$run/logs/timing.txt"
    else say "FAILED GPU $run"; fi
  done
done
"$LIMOSAT_PY" "$here/step1_score.py" --ref fixmix_pf --arm lora_v2 --windows jul,oct --coherent --sic 2>&1 \
  | grep -vi warn | grep -v "^  " | tee "$EXP/scores/lora_v2_vs_fixmix_pf.txt"
for w in jul oct; do
  "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_lora_v2_$w.png" --ref fixmix_pf --arm lora_v2 \
    --cases "$here/cases_seasons.json" --aoi R2-north-greenland-pack --aoi P1-fram --aoi P4-nansen-barents > /dev/null 2>&1
done
say "LORA DONE"
