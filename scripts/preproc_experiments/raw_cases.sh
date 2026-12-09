#!/usr/bin/env bash
# Raw-match cases (raw_cases.py): stream vae + fixmix_pf for each case's two passes, run them with every match kept
# (no compaction). One matcher process each, alongside step 1. Log: $EXP/logs/raw_cases.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
DL=/Data/limosat/deformation/eloftr-preproc
"$LIMOSAT_PY" "$here/raw_cases.py" || exit 1
for spec in rawb:P4-nansen-barents rawf:P1-fram rawg:R2-north-greenland-pack; do
  case=${spec%%:*}; aoi=${spec#*:}
  for d in passes frames; do
    mkdir -p "$DL/$d/$case"; [[ -e $EXP/$d/$case ]] || ln -s "$DL/$d/$case" "$EXP/$d/$case"
  done
  echo "== $(date +%T) stream $case $aoi"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases_raw.json" "$case" "$aoi" --workers 8 --batch-frames 12 \
    --arms vae,fixmix_pf || { echo "FAILED stream $case"; continue; }
  for arm in vae fixmix_pf; do
    run=$case-$aoi-$arm
    echo "== $(date +%T) GPU $run"
    timeout 1h bash "$here/run_arm.sh" "$run" 1 || echo "FAILED $run"
    tail -2 "$EXP/runs/$run/logs/timing.txt" 2>/dev/null
  done
done
echo "== $(date +%T) RAW DONE"
