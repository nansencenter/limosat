#!/usr/bin/env bash
# Overnight 8-9 Dec, S2 (+ S3 streaming). Log: $EXP/logs/overnight_s2.log
#  1. CPU: stream hvtex_ia_noclahe for every summer pass (fast s1denoise), render arm fixmix (T3 setting
#     fus_nogate_gauss1_tile160) per pass and build its catalogue.
#  2. GPU (background): full runs aug-<aoi>-fixmix for R2, P1, P4, compacted after each.
#  3. CPU meanwhile: stream January R2 (vae, hh_ia_noclahe, hvtex_ia_noclahe) and P2 (hvtex_ia_noclahe) for the winter
#     sweep (pairs for the winter selection come from the compacted jan runs).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
aois="R2-north-greenland-pack P1-fram P4-nansen-barents"
setting=fus_nogate_gauss1_tile160
for aoi in $aois; do
  echo "== $(date +%T) stream aug $aoi hvtex_ia_noclahe"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" aug "$aoi" --workers 20 --batch-frames 12 \
    --arms hvtex_ia_noclahe || echo "FAILED stream aug $aoi"
  "$LIMOSAT_PY" "$here/render_arm.py" aug "$aoi" fixmix $setting --workers 8 || echo "FAILED render $aoi"
  "$LIMOSAT_PY" "$here/stitch_aoi.py" "$here/cases.json" aug fixmix --aoi "$aoi" --workers 8 || echo "FAILED stitch $aoi"
done
if grep -q "^FAILED" "$EXP/logs/overnight_s2.log"; then echo "STOP: summer inputs failed"; exit 1; fi
echo "== $(date +%T) summer inputs ready"
gpu() {
  for run in "$@"; do
    echo "== $(date +%T) GPU $run"
    if bash "$here/run_arm.sh" "$run" 4; then
      "$LIMOSAT_PY" "$here/compact_run.py" "$run"; tail -2 "$EXP/runs/$run/logs/timing.txt"
    else
      echo "FAILED $run"
    fi
  done
}
gpu aug-R2-north-greenland-pack-fixmix aug-P1-fram-fixmix aug-P4-nansen-barents-fixmix &
gpu_pid=$!
echo "== $(date +%T) stream jan R2"
"$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" jan R2-north-greenland-pack --workers 20 --batch-frames 12 \
  --arms vae,hh_ia_noclahe,hvtex_ia_noclahe || echo "FAILED stream jan R2"
echo "== $(date +%T) stream jan P2"
"$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" jan P2-beaufort-shear --workers 20 --batch-frames 12 \
  --arms hvtex_ia_noclahe || echo "FAILED stream jan P2"
du -sh "$EXP/passes/jan"
wait $gpu_pid
echo "== $(date +%T) summer fixmix runs done"
echo "== $(date +%T) DONE"
