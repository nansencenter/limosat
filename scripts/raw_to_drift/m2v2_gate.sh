#!/usr/bin/env bash
# M2 gate for v2 products (Vega): Nansat-free stage 2, raw HV + NESZ, read-time NERSC texture denoising at 80 m.
# Builds the v2 products of the gate frames, one read-time run per AOI-week (arm fixmix_rt2) and queues the GPU runs.
# Compared afterwards against fixmix_pf (stored) and fixmix_rt (v1 products) with step1_score / pair_diff.
# Usage: m2v2_gate.sh PRODUCT_DIR FRAME_LIST      Log: $EXP/rt/logs/m2v2_gate.log
set -uo pipefail
source /Home/seachu/eloftr-preproc-exp/code/env_vega.sh
RT=$EXP/rt
PH=$1
FRAMES=$2
RUNS=$PH/runs
HERE=$RT/limosat/scripts/raw_to_drift
mkdir -p "$RUNS" "$RT/logs"

echo "== $(date +%T) products"
preproc "$HERE/make_physical.py" "$PH" "$FRAMES" --workers 16 > "$RT/logs/phys_v2.log" 2>&1
echo "== $(date +%T) products: $(ls $PH/*.tif | wc -l), failed: $(grep -c failed $RT/logs/phys_v2.log)"

export PYTHONPATH=$RT/limosat
ORDER="oct:P1-fram oct:P4-nansen-barents jul:P1-fram jul:P4-nansen-barents oct:R2-north-greenland-pack jul:R2-north-greenland-pack"
queue=()
for wa in $ORDER; do
  w=${wa%%:*}; aoi=${wa#*:}
  name=$w-$aoi-fixmix_rt2
  mkdir -p "$RUNS/$name"
  [[ -e $EXP/runs/$name ]] || ln -s "$RUNS/$name" "$EXP/runs/$name"
  "$LIMOSAT_PY" "$HERE/build_mosaic_runs.py" --window "$w" --aoi "$aoi" --phys "$PH" --arm fixmix_rt2 \
    --manifest-root "$RT/manifests_v2"
  queue+=("$name")
done

for name in "${queue[@]}"; do
  if grep -q compose "$EXP/runs/$name/logs/timing.txt" 2>/dev/null; then echo "== skip $name"; continue; fi
  echo "== $(date +%T) GPU $name"
  timeout 4h bash "$HERE/rt_run.sh" "$name" 3 || echo "FAILED $name"
  tail -3 "$EXP/runs/$name/logs/timing.txt"
done
echo "== $(date +%T) M2V2 GATE RUNS DONE"
