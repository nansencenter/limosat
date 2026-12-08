#!/usr/bin/env bash
# Overnight primitive training (T7 untrained fusion did not beat the best blend). Log: $EXP/logs/overnight_train.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
for aoi in R2-north-greenland-pack P1-fram P4-nansen-barents; do
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hh hh_D --workers 6
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hv fus_nogate_hv10 --workers 6
done
echo "== $(date +%T) prep"
"$LIMOSAT_PY" "$here/train_adapter.py" prep || { echo "FAILED prep"; exit 1; }
until grep -qE "^== [0-9:]+ DONE" "$EXP/logs/overnight_s3.log" && grep -q "S2REDO DONE" "$EXP/logs/s2_redo.log"; do
  sleep 60
done
echo "== $(date +%T) train"
"$LIMOSAT_PY" "$here/train_adapter.py" train --steps 4000 || { echo "FAILED train"; exit 1; }
"$LIMOSAT_PY" "$here/train_adapter.py" render || { echo "FAILED render"; exit 1; }
echo "== $(date +%T) evaluate"
"$LIMOSAT_PY" "$here/t3_sweep.py" run --workers 4 --only adapter_init,adapter_v1
"$LIMOSAT_PY" "$here/t3_score.py" --vs ref_vae > "$EXP/scores/adapter_vs_vae.txt" 2>&1
"$LIMOSAT_PY" "$here/t3_score.py" --vs fus_nogate_gauss1_tile160 > "$EXP/scores/adapter_vs_best.txt" 2>&1
echo "== $(date +%T) TRAIN DONE"
