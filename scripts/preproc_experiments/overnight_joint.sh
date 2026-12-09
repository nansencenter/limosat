#!/usr/bin/env bash
# Overnight 9-10 Dec: finish step 1, then the joint model (input layer + LoRA) vs the frozen input layer vs fixmix.
# Log: $EXP/logs/overnight_joint.log. Decision it feeds: keep fixmix as the default, or move to the learned approach.
#  1. wait for step 1; final table (land nodes excluded) + spatial maps for jun, oct, jan
#  2. storage: delete step-1 vae pass images on /Data/limosat (runs are scored; regenerable) and retired Home arms
#  3. stream no-CLAHE HH/HV channels: jun, sep (training), then jul, oct (held-out test)
#  4. train frozen (adp_v1) and joint (jnt_v1) concurrently on jun + aug + sep pseudo-labels
#  5. held-out test: render both on jul and oct, full pipeline runs (joint with the LoRA-merged checkpoint)
#  6. scores vs vae and vs fixmix_pf + spatial maps
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here${PYTHONPATH:+:$PYTHONPATH}
DL=/Data/limosat/deformation/eloftr-preproc
AOIS="R2-north-greenland-pack P1-fram P4-nansen-barents"
free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }
say() { echo "== $(date +%T) $*"; }

# 1. step 1
for k in $(seq 1 240); do grep -qE "STEP1 DONE|STOP" "$EXP/logs/step1.log" && break; sleep 60; done
grep -q "STEP1 DONE" "$EXP/logs/step1.log" || say "WARNING step 1 did not report DONE; continuing"
say "step 1 scores"
"$LIMOSAT_PY" "$here/step1_score.py" --coherent > "$EXP/scores/step1.txt" 2>&1
grep -v -i warn "$EXP/scores/step1.txt"
for w in jun oct; do
  "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_gain_$w.png" --aoi R2-north-greenland-pack --aoi P1-fram \
    --aoi P4-nansen-barents > /dev/null 2>&1 || say "FAILED map $w"
done
"$LIMOSAT_PY" "$here/spatial_gain.py" jan "$EXP/tmp/spatial_gain_jan.png" > /dev/null 2>&1 || say "FAILED map jan"

# 2. storage
say "storage before: Home $(free_gb /Home/seachu) GB fs, /Data/limosat $(free_gb /Data/limosat) GB"
find "$DL/passes" -path "*/vae/*.tiff" -delete
for aoi in $AOIS; do
  for arm in t_hh t_hv t_hh1 t_hv1 adapter_v1; do find "$EXP/passes/aug/$aoi/$arm" -name "*.tiff" -delete 2>/dev/null; done
done
for arm in hh hh_ia hh_ia_lee hvtex_ia vae_hvtex; do
  find "$EXP/passes/jan/P2-beaufort-shear/$arm" -name "*.tiff" -delete 2>/dev/null
done
say "storage after: /Data/limosat $(free_gb /Data/limosat) GB"

# 3. channels
stream() {  # WINDOW
  for aoi in $AOIS; do
    if (( $(free_gb /Data/limosat) < 2 )); then say "STOP streaming $1 $aoi: /Data/limosat nearly full"; return 1; fi
    say "stream $1 $aoi no-CLAHE channels"
    "$LIMOSAT_PY" "$here/stream_aoi.py" "$here/cases_seasons.json" "$1" "$aoi" --workers 20 --batch-frames 12 \
      --arms hh_ia_noclahe,hvtex_ia_noclahe > /dev/null 2>&1 || say "FAILED stream $1 $aoi"
  done
  say "free /Data/limosat $(free_gb /Data/limosat) GB"
}
stream jun; stream sep

# 4. training (both at once; ~1 h each)
say "index"
"$LIMOSAT_PY" "$here/train_joint.py" index 2>&1 | grep -vi warn
"$LIMOSAT_PY" "$here/train_joint.py" train --mode frozen --out adp_v1 > "$EXP/logs/train_adp_v1.log" 2>&1 &
p1=$!
"$LIMOSAT_PY" "$here/train_joint.py" train --mode joint --out jnt_v1 > "$EXP/logs/train_jnt_v1.log" 2>&1 &
p2=$!
stream jul; stream oct
wait $p1 $p2
tail -2 "$EXP/train/adp_v1.log" "$EXP/train/jnt_v1.log"
"$LIMOSAT_PY" "$here/train_joint.py" ckpt --name jnt_v1 2>&1 | grep -vi warn

# 5. held-out test, one window at a time (render, runs, compact, drop the rendered images)
for w in jul oct; do
  if (( $(free_gb /Data/limosat) < 3 )); then   # training channels of jun/sep are regenerable
    say "freeing jun/sep no-CLAHE channels"; find "$DL/passes/jun" "$DL/passes/sep" -path "*noclahe/*.tiff" -delete
  fi
  for name in adp_v1 jnt_v1; do
    say "render $name $w"
    "$LIMOSAT_PY" "$here/train_joint.py" render --name $name --windows $w 2>&1 | grep -vi warn
    for aoi in $AOIS; do
      "$LIMOSAT_PY" "$here/stitch_aoi.py" "$here/cases_seasons.json" $w $name --aoi $aoi > /dev/null 2>&1
      run=$w-$aoi-$name
      if [[ $name == jnt_v1 ]]; then
        "$LIMOSAT_PY" - "$EXP/runs/$run/control/config.json" "$EXP/train/jnt_v1_eloftr.ckpt" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["matcher"]["checkpoint"] = sys.argv[2]
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
EOF
      fi
      say "GPU $run"
      if timeout 3h bash "$here/run_arm.sh" "$run" 4; then
        "$LIMOSAT_PY" "$here/compact_run.py" "$run" > /dev/null 2>&1; tail -3 "$EXP/runs/$run/logs/timing.txt"
      else
        say "FAILED GPU $run"
      fi
    done
  done
  # keep one AOI's rendered images per model for figures, drop the rest
  for name in adp_v1 jnt_v1; do
    find "$DL/passes/$w/P1-fram/$name" "$DL/passes/$w/P4-nansen-barents/$name" -name "*.tiff" -delete 2>/dev/null
  done
done

# 6. scores + maps
for name in adp_v1 jnt_v1; do
  for ref in vae fixmix_pf; do
    say "score $name vs $ref"
    "$LIMOSAT_PY" "$here/step1_score.py" --ref $ref --arm $name --windows jul,oct --coherent 2>&1 | grep -vi warn \
      | tee "$EXP/scores/${name}_vs_${ref}.txt"
  done
  for w in jul oct; do
    "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_${name}_vs_fixmix_$w.png" --ref fixmix_pf --arm $name \
      --aoi R2-north-greenland-pack > /dev/null 2>&1 || say "FAILED map $name $w"
  done
done
say "free /Data/limosat $(free_gb /Data/limosat) GB"
say "JOINT DONE"
