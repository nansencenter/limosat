#!/usr/bin/env bash
# After January: stream August (CPU) once the January stream ends, and queue August matching after the January queue.
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
until grep -q "DONE" "$EXP/logs/stream_jan.log"; do sleep 60; done
bash "$here/stream_window.sh" aug R2-north-greenland-pack P1-fram P4-nansen-barents > "$EXP/logs/stream_aug.log" 2>&1 &
until grep -q "DONE" "$EXP/logs/gpu_jan.log"; do sleep 60; done
bash "$here/gpu_queue.sh" aug R2-north-greenland-pack P1-fram P4-nansen-barents > "$EXP/logs/gpu_aug.log" 2>&1
wait
