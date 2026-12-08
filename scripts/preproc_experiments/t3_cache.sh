#!/usr/bin/env bash
# T3 cache (CPU, Vega): the no-CLAHE HV texture dB passes for the sweep pairs only, then hardlink hh+hv caches.
# Log: $EXP/logs/t3_cache.log
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
for aoi in R2-north-greenland-pack P1-fram P4-nansen-barents; do
  echo "== $(date +%T) $aoi"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases.json" aug "$aoi" --arms hvtex_ia_noclahe \
    --passes "$EXP/t3/passes_$aoi.txt" --batch-frames 16 --workers 16
done
"$LIMOSAT_PY" "$here/t3_sweep.py" cache
du -sh "$EXP/t3"
echo "== $(date +%T) DONE"
