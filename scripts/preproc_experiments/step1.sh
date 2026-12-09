#!/usr/bin/env bash
# Trained-adapter plan, step 1 (9 Dec 2026): commit fixmix as a per-frame arm (fixmix_pf, make_arms.py) and test it
# against vae across the seasons. Log: $EXP/logs/step1.log
#  A. August: fixmix_pf for R2, P1, P4 -> per-frame CLAHE vs the per-pass fixmix runs already scored (same pairs).
#  B. 2020 weeks in Jun, Jul, Sep, Oct (cases_seasons.json): vae + fixmix_pf for every AOI with raw frames on Vega.
#  C. January: fixmix_pf for R2, P2 (vae runs exist); vae + fixmix_pf for P1, P3, P4.
# Pass images of new windows (and the new January arms) live on /Data/limosat (not the Home quota); runs stay in Home.
# CPU streams one AOI after another; a background GPU worker runs the queue (run_arm.sh, then compact_run.py).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC${PYTHONPATH:+:$PYTHONPATH}
DL=/Data/limosat/deformation/eloftr-preproc   # /Data/limosat itself is root-owned; deformation/ is ours
MIN_FRAMES=6
queue=$EXP/lists/step1_gpu_queue.txt
: > "$queue"

free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
guard() {  # stop before a quota hit (Home is shared with other writers; /Data/limosat is 15 GB)
  local h d
  h=$(free_gb /Home/seachu); d=$(free_gb /Data/limosat)
  if (( d < 3 )); then  # free space: delete CLAHE pass images of runs that are already compacted
    for f in "$EXP"/runs/*/control/compacted; do
      python3 - "$(dirname "$f")/catalogue.json" "$DL" <<'EOF'
import json, os, sys
n = 0
for f in json.load(open(sys.argv[1]))["features"]:
    p = f["properties"]["filepath"]
    if os.path.exists(p) and os.path.realpath(p).startswith(sys.argv[2]):
        os.remove(p); n += 1
if n: print(f"   freed {n} pass images of {sys.argv[1].split('/')[-3]}")
EOF
    done
    d=$(free_gb /Data/limosat)
  fi
  echo "   free: Home ${h} GB, /Data/limosat ${d} GB"
  if (( d < 2 )); then echo "STOP: /Data/limosat nearly full"; return 1; fi
}

gpu_worker() {
  local done_lines=0 line
  while true; do
    line=$(sed -n "$((done_lines + 1))p" "$queue")
    if [[ -z $line ]]; then sleep 30; continue; fi
    done_lines=$((done_lines + 1))
    [[ $line == END ]] && break
    if grep -q compose "$EXP/runs/$line/logs/timing.txt" 2>/dev/null; then echo "== skip $line (done)"; continue; fi
    echo "== $(date +%T) GPU $line"
    if timeout 3h bash "$here/run_arm.sh" "$line" 4; then
      "$LIMOSAT_PY" "$here/compact_run.py" "$line" && touch "$EXP/runs/$line/control/compacted"
      tail -3 "$EXP/runs/$line/logs/timing.txt"
    else
      echo "FAILED GPU $line"
    fi
  done
  echo "== $(date +%T) GPU worker done"
}

stream() {  # CASES WINDOW AOI ARMS
  local cases=$1 w=$2 aoi=$3 arms=$4
  guard || return 1
  echo "== $(date +%T) stream $w $aoi $arms"
  "$LIMOSAT_PY" "$here/stream_aoi.py" "$cases" "$w" "$aoi" --workers 20 --batch-frames 12 --arms "$arms" \
    || { echo "FAILED stream $w $aoi"; return 0; }
  for arm in ${arms//,/ }; do echo "$w-$aoi-$arm" >> "$queue"; done
}

link_dir() {  # make $1 a symlink into /Data/limosat ($2), unless it already holds data
  mkdir -p "$2" || { echo "STOP: cannot create $2"; exit 1; }
  if [[ -L $1 ]]; then return; fi
  if [[ -e $1 ]]; then rmdir "$1" 2>/dev/null || { echo "   keep existing $1"; return; }; fi
  mkdir -p "$(dirname "$1")"; ln -s "$2" "$1"
}

gpu_worker &
gpu_pid=$!
trap 'kill $gpu_pid 2>/dev/null' EXIT   # never leave the GPU worker waiting for a queue that will not end

# A. August, per-frame fixmix
for aoi in R2-north-greenland-pack P1-fram P4-nansen-barents; do
  link_dir "$EXP/passes/aug/$aoi/fixmix_pf" "$DL/passes/aug/$aoi/fixmix_pf"
  stream "$here/cases.json" aug "$aoi" fixmix_pf || break
done

# B. Seasons
for w in jun jul sep oct; do
  link_dir "$EXP/passes/$w" "$DL/passes/$w"
  link_dir "$EXP/frames/$w" "$DL/frames/$w"
  for aoi in $("$LIMOSAT_PY" -c "import json,sys; d=json.load(open('$EXP/lists/frames_$w.json'))
print(' '.join(k for k, v in sorted(d.items(), key=lambda kv: -len(kv[1])) if len(v) >= $MIN_FRAMES))"); do
    stream "$here/cases_seasons.json" "$w" "$aoi" vae,fixmix_pf || break 2
  done
done

# C. January
for aoi in R2-north-greenland-pack P2-beaufort-shear; do
  link_dir "$EXP/passes/jan/$aoi/fixmix_pf" "$DL/passes/jan/$aoi/fixmix_pf"
  stream "$here/cases.json" jan "$aoi" fixmix_pf || break
done
for aoi in P3-beaufort-pack P4-nansen-barents P1-fram; do
  for arm in vae fixmix_pf; do link_dir "$EXP/passes/jan/$aoi/$arm" "$DL/passes/jan/$aoi/$arm"; done
  stream "$here/cases.json" jan "$aoi" vae,fixmix_pf || break
done

echo END >> "$queue"
wait $gpu_pid
du -sh "$DL" 2>/dev/null
echo "== $(date +%T) STEP1 DONE"
