#!/usr/bin/env bash
# Make and stitch the summer arm set for the August AOIs (CPU). Log: $EXP/logs/stream_aug.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
arms=vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia,hhhv_snr,hh_ia_ml
for aoi in R2-north-greenland-pack P1-fram P4-nansen-barents; do
  echo "== $(date +%T) aug $aoi"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" aug "$aoi" --workers 20 --batch-frames 12 --arms $arms || echo "FAILED $aoi"
  du -sh "$EXP/passes/aug/$aoi" 2>/dev/null
done
echo "== $(date +%T) DONE"
