#!/usr/bin/env bash
# T3 launcher (Vega): wait for the summer GPU queue to end (DONE or FAILED in logs/summer_queue.log) and for the T3
# cache (DONE in logs/t3_cache.log), then run the sweep with 4 GPU workers and score it.
# Log: $EXP/logs/t3_launch.log (sweep progress also in $EXP/t3/run.log)
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
until grep -qE "== [0-9:]+ DONE|FAILED" "$EXP/logs/summer_queue.log" && grep -q "DONE" "$EXP/logs/t3_cache.log"; do
  sleep 60
done
echo "== $(date +%T) sweep start"
"$LIMOSAT_PY" "$here/t3_sweep.py" run --workers 4
echo "== $(date +%T) sweep end"
"$LIMOSAT_PY" "$here/t3_score.py" --csv "$EXP/scores/t3.csv" > "$EXP/scores/t3.txt" 2>&1
cat "$EXP/scores/t3.txt"
du -sh "$EXP/t3"
echo "== $(date +%T) DONE"
