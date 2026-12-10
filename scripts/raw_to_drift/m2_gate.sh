#!/usr/bin/env bash
# M2 gate driver (Vega). Waits for the physical products, builds the read-time runs (u16 and 8-bit), a rerun of the
# stored fixmix_pf runs (the noise floor), compares rendered passes with the stored ones, and queues the GPU runs.
# Run directories live next to the products (Home quota); $EXP/runs/<name> are symlinks to them.
# Usage: m2_gate.sh PRODUCT_DIR      Log: $EXP/rt/logs/m2_gate.log
set -uo pipefail
source /Home/seachu/eloftr-preproc-exp/code/env_vega.sh
RT=$EXP/rt
PH=$1
RUNS=$PH/runs
HERE=$RT/limosat/scripts/raw_to_drift
export PYTHONPATH=$RT/limosat
mkdir -p "$RUNS"
while pgrep -f "make_physical.py $PH" > /dev/null; do sleep 60; done
# the M1 test frame was made before the banding summary needed 8 blocks: remake it with this code
first=$(head -1 "$RT/m2_frames.txt"); scene=$(basename "$first" .zip)
if ! grep -q '"code_commit": "'"$(python3 -c "import json;print(json.load(open('$RT/limosat/CODE_VERSION'))['code_commit'])")" "$PH/$scene.json"; then
  rm -f "$PH/$scene.tif" "$PH/$scene.json"
  preproc "$HERE/make_physical.py" "$PH" "$first" --workers 1 | tail -1
fi
echo "== $(date +%T) products: $(ls $PH/*.tif | wc -l), failed: $(grep -c failed $RT/logs/phys_all.log)"

link_run() {  # create the run under $RUNS and link it from $EXP/runs
  local name=$1
  mkdir -p "$RUNS/$name"
  [[ -e $EXP/runs/$name ]] || ln -s "$RUNS/$name" "$EXP/runs/$name"
}

ORDER="oct:P1-fram oct:P4-nansen-barents jul:P1-fram jul:P4-nansen-barents oct:R2-north-greenland-pack jul:R2-north-greenland-pack"
queue=()
for wa in $ORDER; do
  w=${wa%%:*}; aoi=${wa#*:}
  for spec in fixmix_rt:u16 fixmix_rt8:u8; do
    arm=${spec%%:*}; q=${spec#*:}
    link_run "$w-$aoi-$arm"
    "$LIMOSAT_PY" "$HERE/build_mosaic_runs.py" --window "$w" --aoi "$aoi" --phys "$PH" --arm "$arm" --quantisation "$q"
    queue+=("$w-$aoi-$arm")
  done
  name=$w-$aoi-fixmix_pf_rerun
  link_run "$name"
  mkdir -p "$RUNS/$name/control" "$RUNS/$name/logs"
  "$LIMOSAT_PY" - "$EXP/runs/$w-$aoi-fixmix_pf" "$RUNS/$name" <<'PY'
import json, sys
from pathlib import Path
ref, run = Path(sys.argv[1]), Path(sys.argv[2])
config = json.loads((ref / "control/config.json").read_text())
(run / "control/catalogue.json").write_text((ref / "control/catalogue.json").read_text())
link = Path("/Home/seachu/eloftr-preproc-exp/runs") / run.name
for key, value in {"run_id": run.name, "catalogue": link / "control/catalogue.json",
                   "database": link / "outputs/limosat.sqlite", "output_directory": link / "outputs",
                   "pair_product_directory": link / "work/pair-products",
                   "scene_checksums": link / "control/scene-checksums.json"}.items():
    config[key] = str(value)
(run / "control/config.json").write_text(json.dumps(config, indent=1, sort_keys=True))
PY
  queue+=("$name")
done

# image check on the CPU while the GPU runs
(
  for wa in $ORDER; do
    w=${wa%%:*}; aoi=${wa#*:}
    nice "$LIMOSAT_PY" "$HERE/compare_passes.py" "$RT/manifests/$w/$aoi/fixmix_rt" "$RT/m2/compare/$w-$aoi" \
      > "$RT/logs/compare_$w-$aoi.log" 2>&1
  done
  echo "== $(date +%T) image comparison done"
) &

for name in "${queue[@]}"; do
  if grep -q compose "$EXP/runs/$name/logs/timing.txt" 2>/dev/null; then echo "== skip $name"; continue; fi
  echo "== $(date +%T) GPU $name"
  timeout 4h bash "$HERE/rt_run.sh" "$name" 3 || echo "FAILED $name"
  tail -3 "$EXP/runs/$name/logs/timing.txt"
done
wait
echo "== $(date +%T) M2 GATE RUNS DONE"
