#!/usr/bin/env bash
# Overnight S3: winter T3 sweep (T3_WINDOW=jan, $EXP/t3_jan) once overnight_s2.sh is done (streams + GPU free).
# Log: $EXP/logs/overnight_s3.log; scores in $EXP/scores/t3_jan.txt (vs ref_vae) and t3_jan_motion.txt.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
until grep -qE "^== [0-9:]+ DONE|^STOP" "$EXP/logs/overnight_s2.log"; do sleep 60; done
grep -q "^STOP" "$EXP/logs/overnight_s2.log" && { echo "S2 stopped, S3 not started"; exit 1; }
echo "== $(date +%T) winter select"
export T3_WINDOW=jan
"$LIMOSAT_PY" "$here/t3_sweep.py" select || { echo "FAILED select"; exit 1; }
"$LIMOSAT_PY" "$here/t3_sweep.py" cache
echo "== $(date +%T) winter sweep"
"$LIMOSAT_PY" "$here/t3_sweep.py" run --workers 4
"$LIMOSAT_PY" "$here/t3_score.py" --vs ref_vae --csv "$EXP/scores/t3_jan.csv" > "$EXP/scores/t3_jan.txt" 2>&1
"$LIMOSAT_PY" "$here/t3_motion_check.py" --focus ref_vae,fus_D,fus_nogate,fus_nogate_gauss1_tile160,fus_nogate_hv10 \
  > "$EXP/scores/t3_jan_motion.txt" 2>&1
echo "== $(date +%T) summer extra setting"
unset T3_WINDOW
"$LIMOSAT_PY" "$here/t3_sweep.py" run --workers 4 --only fus_nogate_hv03_gauss1
"$LIMOSAT_PY" "$here/t3_score.py" --vs ref_vae --csv "$EXP/scores/t3_vs_vae.csv" > "$EXP/scores/t3_vs_vae.txt" 2>&1
echo "== $(date +%T) DONE"
