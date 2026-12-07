#!/usr/bin/env bash
# Preprocessing experiment, step 3 (GPU, Vega): plan, match and compose one arm-AOI run.
# Usage: run_arm.sh RUN_NAME [PROCESSES]      (PROCESSES matcher processes share GPU 0; default 4, ~4 GB GPU each)
# Stages are resumable: completed pair products are kept and reused if the run is started again.
set -euo pipefail
source "$(dirname "$0")/env_vega.sh"
run=$EXP/runs/$1
processes=${2:-4}
config=$run/control/config.json
[[ -f $config ]] || { echo "no $config" >&2; exit 1; }
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
limosat() { nice "$LIMOSAT_PY" -m limosat "$@"; }
cd "$run"
log=$run/logs
{ date; nvidia-smi --query-gpu=memory.used,memory.total --format=csv; } > "$log/start.txt"
limosat plan "$config" > control/plan.json 2> "$log/plan.err"
limosat prepare "$config" > control/prepare.json 2> "$log/prepare.err"
start=$(date +%s)
for (( k = 0; k < processes; k++ )); do
  limosat pairs "$config" --batch-index "$k" --batch-count "$processes" \
    > "$log/pairs-$k.out" 2> "$log/pairs-$k.err" &
done
wait
echo "pairs $(( $(date +%s) - start )) s" >> "$log/timing.txt"
start=$(date +%s)
limosat compose "$config" "$run/outputs/primary-composition" > "$log/compose.out" 2> "$log/compose.err"
echo "compose $(( $(date +%s) - start )) s" >> "$log/timing.txt"
du -sh "$run" >> "$log/timing.txt"
