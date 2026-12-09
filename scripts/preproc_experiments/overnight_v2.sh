#!/usr/bin/env bash
# Night of 9-10 Dec, round 2 of the joint model. Log: $EXP/logs/overnight_v2.log
# jnt_v1 put ~20 % of nodes on open water (ASI <= 5 %) vs ~1-2 % for fixmix. v2 changes: open-water negatives
# (raw coarse similarity on water cells pushed below the production threshold), water tiles, and target-window jitter.
#   lora_v2: fixmix_pf input as is + LoRA (isolates the matcher; needs no new images)
#   jnt_v2:  learned input layer + LoRA (renders go to Home: /Data/limosat is full until NFS snapshots rotate)
# Test: jul + oct 2020 (held out), R2/P1/P4, vs fixmix_pf; scores split by ASI class (ice / MIZ / water).
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here${PYTHONPATH:+:$PYTHONPATH}
export JOINT_TRAIN_WINDOWS=jun,aug JOINT_INDEX=joint_index_v2.json
AOIS="R2-north-greenland-pack P1-fram P4-nansen-barents"
say() { echo "== $(date +%T) $*"; }

if [[ ! -s "$EXP/train/$JOINT_INDEX" ]]; then
  say "index (water tiles)"
  "$LIMOSAT_PY" "$here/train_joint.py" index --water 2>&1 | grep -vi warn
  [[ -s "$EXP/train/$JOINT_INDEX" ]] || { say "FAILED index"; exit 1; }
fi
"$LIMOSAT_PY" "$here/train_joint.py" train --mode joint --input fixmix --neg-weight 1 --out lora_v2 \
  > "$EXP/logs/train_lora_v2.log" 2>&1 &
p1=$!
"$LIMOSAT_PY" "$here/train_joint.py" train --mode joint --input layer --neg-weight 1 --out jnt_v2 \
  > "$EXP/logs/train_jnt_v2.log" 2>&1 &
p2=$!
wait $p1 $p2
tail -1 "$EXP/train/lora_v2.log" "$EXP/train/jnt_v2.log"
for name in lora_v2 jnt_v2; do
  "$LIMOSAT_PY" "$here/train_joint.py" ckpt --name $name 2>&1 | grep -vi warn
done

clone() {  # RUN_FROM RUN_TO CKPT: same catalogue (same images), new matcher checkpoint
  local from=$EXP/runs/$1 to=$EXP/runs/$2
  mkdir -p "$to/control" "$to/logs"
  for f in catalogue.json scene-checksums.json config.json; do sed "s#/runs/$1/#/runs/$2/#g; s#\"$1\"#\"$2\"#g" \
    "$from/control/$f" > "$to/control/$f"; done
  "$LIMOSAT_PY" - "$to/control/config.json" "$3" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["matcher"]["checkpoint"] = sys.argv[2]
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
EOF
}

gpu() {  # RUN
  say "GPU $1"
  if timeout 3h bash "$here/run_arm.sh" "$1" 4; then
    "$LIMOSAT_PY" "$here/compact_run.py" "$1" > /dev/null 2>&1; tail -1 "$EXP/runs/$1/logs/timing.txt"
  else
    say "FAILED GPU $1"
  fi
}

# lora_v2 first (cheap: no images)
for w in jul oct; do
  for aoi in $AOIS; do
    clone "$w-$aoi-fixmix_pf" "$w-$aoi-lora_v2" "$EXP/train/lora_v2_eloftr.ckpt"
    gpu "$w-$aoi-lora_v2"
  done
done
say "score lora_v2"
"$LIMOSAT_PY" "$here/step1_score.py" --ref fixmix_pf --arm lora_v2 --windows jul,oct --coherent --sic 2>&1 \
  | grep -vi warn | grep -v "^  " | tee "$EXP/scores/lora_v2_vs_fixmix_pf.txt"

# jnt_v2: renders on Home (one window at a time, deleted after the runs)
for w in jul oct; do
  for aoi in $AOIS; do
    mkdir -p "$EXP/renders/$w/$aoi/jnt_v2"; ln -sfn "$EXP/renders/$w/$aoi/jnt_v2" "$EXP/passes/$w/$aoi/jnt_v2"
  done
  say "render jnt_v2 $w"
  "$LIMOSAT_PY" "$here/train_joint.py" render --name jnt_v2 --windows $w 2>&1 | grep -vi warn
  for aoi in $AOIS; do
    "$LIMOSAT_PY" "$here/stitch_aoi.py" "$here/cases_seasons.json" $w jnt_v2 --aoi $aoi > /dev/null 2>&1
    "$LIMOSAT_PY" - "$EXP/runs/$w-$aoi-jnt_v2/control/config.json" "$EXP/train/jnt_v2_eloftr.ckpt" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["matcher"]["checkpoint"] = sys.argv[2]
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
EOF
    gpu "$w-$aoi-jnt_v2"
  done
  find "$EXP/renders/$w/P1-fram" "$EXP/renders/$w/P4-nansen-barents" -name "*.tiff" -delete
done
say "score jnt_v2"
"$LIMOSAT_PY" "$here/step1_score.py" --ref fixmix_pf --arm jnt_v2 --windows jul,oct --coherent --sic 2>&1 \
  | grep -vi warn | grep -v "^  " | tee "$EXP/scores/jnt_v2_vs_fixmix_pf.txt"
for name in lora_v2 jnt_v2; do
  for w in jul oct; do
    "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_${name}_$w.png" --ref fixmix_pf --arm $name \
      --cases "$here/cases_seasons.json" --aoi R2-north-greenland-pack --aoi P1-fram --aoi P4-nansen-barents \
      > /dev/null 2>&1 || say "FAILED map $name $w"
  done
done
say "V2 DONE"
