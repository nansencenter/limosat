#!/usr/bin/env bash
# 9 Dec early: (a) adapter_v1 as a full arm on all summer pairs (full pipeline, like S2);
# (b) adapter_v2 trained on the best blend's sigma-1 channels, tested on the 20 T3 pairs. Log: $EXP/logs/morning.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here
aois="R2-north-greenland-pack P1-fram P4-nansen-barents"
for aoi in $aois; do
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hh hh_D --workers 6
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hv fus_nogate_hv10 --workers 6
done
"$LIMOSAT_PY" "$here/train_adapter.py" arm adapter_v1 || { echo "FAILED arm"; exit 1; }
for aoi in $aois; do "$LIMOSAT_PY" "$here/stitch_aoi.py" "$here/cases.json" aug adapter_v1 --aoi "$aoi" --workers 8; done
"$LIMOSAT_PY" "$here/prune_channels.py" t_hh t_hv
echo "== $(date +%T) adapter_v1 arm ready"
(
  for aoi in $aois; do
    run=aug-$aoi-adapter_v1; echo "== $(date +%T) GPU $run"
    bash "$here/run_arm.sh" "$run" 2 && "$LIMOSAT_PY" "$here/compact_run.py" "$run" || echo "FAILED $run"
  done
  echo "== $(date +%T) V1 RUNS DONE"
) &
for aoi in $aois; do
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hh1 hh_gauss1_tile160 --workers 6
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" t_hv1 hv_gauss1_tile160 --workers 6
done
export ADAPTER_SET=1
"$LIMOSAT_PY" "$here/train_adapter.py" prep || { echo "FAILED prep1"; wait; exit 1; }
rm -f "$EXP/train/tiles_train.npz" "$EXP/train/tiles_val.npz"
"$LIMOSAT_PY" "$here/train_adapter.py" train --steps 6000 --out adapter_v2 || echo "FAILED train v2"
"$LIMOSAT_PY" "$here/train_adapter.py" render --names adapter_init1,adapter_v2 || echo "FAILED render v2"
unset ADAPTER_SET
"$LIMOSAT_PY" "$here/t3_sweep.py" run --workers 3 --only adapter_init1,adapter_v2
"$LIMOSAT_PY" "$here/t3_score.py" --vs ref_vae > "$EXP/scores/adapter_vs_vae.txt" 2>&1
"$LIMOSAT_PY" "$here/t3_score.py" --vs fus_nogate_gauss1_tile160 > "$EXP/scores/adapter_vs_best.txt" 2>&1
echo "== $(date +%T) V2 DONE"
wait
echo "== $(date +%T) MORNING DONE"
