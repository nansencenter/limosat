#!/usr/bin/env bash
# M2 gate (Vega GPU): plan, match and compose one run with the raw-to-drift checkout ($EXP/rt/limosat) on PYTHONPATH.
# Same stages as scripts/preproc_experiments/run_arm.sh. Usage: rt_run.sh RUN_NAME [PROCESSES]
set -euo pipefail
source /Home/seachu/eloftr-preproc-exp/code/env_vega.sh
export LIMOSAT_SRC=$EXP/rt/limosat
run=$EXP/runs/$1
processes=${2:-3}
config=$run/control/config.json
[[ -f $config ]] || { echo "no $config" >&2; exit 1; }
export PYTHONPATH=$LIMOSAT_SRC
# hold every block of an AOI-week (~40 passes x ~60 blocks) and its frames: ~3 GB + ~5 GB per process
export LIMOSAT_MOSAIC_BLOCKS=${LIMOSAT_MOSAIC_BLOCKS:-4000} LIMOSAT_MOSAIC_FRAMES=${LIMOSAT_MOSAIC_FRAMES:-24}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
limosat() { nice "$LIMOSAT_PY" -m limosat "$@"; }
cd "$run"
log=$run/logs
{ date; nvidia-smi --query-gpu=memory.used,memory.total --format=csv; } > "$log/start.txt"
limosat plan "$config" > control/plan.json 2> "$log/plan.err"
limosat prepare "$config" > control/prepare.json 2> "$log/prepare.err"
start=$(date +%s)
for (( k = 0; k < processes; k++ )); do
  limosat pairs "$config" --batch-index "$k" --batch-count "$processes" > "$log/pairs-$k.out" 2> "$log/pairs-$k.err" &
done
wait
echo "pairs $(( $(date +%s) - start )) s" >> "$log/timing.txt"
start=$(date +%s)
limosat compose "$config" "$run/outputs/primary-composition" > "$log/compose.out" 2> "$log/compose.err"
echo "compose $(( $(date +%s) - start )) s" >> "$log/timing.txt"
"$LIMOSAT_PY" "$EXP/code/compact_run.py" "$1" && touch "$run/control/compacted"
du -sh "$run" >> "$log/timing.txt"
