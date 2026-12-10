#!/usr/bin/env bash
# Round 3 of the joint model (10 Dec night). Log: $EXP/logs/overnight_v3.log
# v1 matched open water (~20 % of water nodes); v2 fixed that but lost 3-15 pp on ice (too strict: recall at the
# production threshold fell). v3 keeps the v2 negatives at weight 0.3, adds a positive hinge (labelled matches above the
# threshold + 5), and selects the checkpoint by validation recall@thr - 2 x water false-match rate.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here${PYTHONPATH:+:$PYTHONPATH}
export JOINT_TRAIN_WINDOWS=jun,aug JOINT_INDEX=joint_index_v2.json
AOIS="R2-north-greenland-pack P1-fram P4-nansen-barents"
say() { echo "== $(date +%T) $*"; }
ARGS="--mode joint --neg-weight 0.3 --pos-weight 1 --select recall"
"$LIMOSAT_PY" "$here/train_joint.py" train $ARGS --input fixmix --out lora_v3 > "$EXP/logs/train_lora_v3.log" 2>&1 &
p1=$!
"$LIMOSAT_PY" "$here/train_joint.py" train $ARGS --input layer --out jnt_v3 > "$EXP/logs/train_jnt_v3.log" 2>&1 &
p2=$!
wait $p1 $p2
grep -E "init|done" "$EXP/train/lora_v3.log" "$EXP/train/jnt_v3.log"
for name in lora_v3 jnt_v3; do "$LIMOSAT_PY" "$here/train_joint.py" ckpt --name $name 2>&1 | grep -vi warn; done

setckpt() {
  "$LIMOSAT_PY" - "$1" "$2" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["matcher"]["checkpoint"] = sys.argv[2]
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
EOF
}
gpu() {
  say "GPU $1"; mkdir -p "$EXP/runs/$1/logs"
  if timeout 3h bash "$here/run_arm.sh" "$1" 4; then
    "$LIMOSAT_PY" "$here/compact_run.py" "$1" > /dev/null 2>&1; tail -n 1 "$EXP/runs/$1/logs/timing.txt"
  else say "FAILED GPU $1"; fi
}
for w in jul oct; do
  for aoi in $AOIS; do   # lora_v3: fixmix_pf images, new checkpoint
    from=$w-$aoi-fixmix_pf; to=$w-$aoi-lora_v3; mkdir -p "$EXP/runs/$to/control"
    for f in catalogue.json scene-checksums.json config.json; do
      sed "s#/runs/$from/#/runs/$to/#g; s#\"$from\"#\"$to\"#g" "$EXP/runs/$from/control/$f" > "$EXP/runs/$to/control/$f"
    done
    setckpt "$EXP/runs/$to/control/config.json" "$EXP/train/lora_v3_eloftr.ckpt"
    gpu "$to"
  done
  for aoi in $AOIS; do
    mkdir -p "$EXP/renders/$w/$aoi/jnt_v3"; ln -sfn "$EXP/renders/$w/$aoi/jnt_v3" "$EXP/passes/$w/$aoi/jnt_v3"
  done
  say "render jnt_v3 $w"
  "$LIMOSAT_PY" "$here/train_joint.py" render --name jnt_v3 --windows $w 2>&1 | grep -vi warn
  for aoi in $AOIS; do
    "$LIMOSAT_PY" "$here/stitch_aoi.py" "$here/cases_seasons.json" $w jnt_v3 --aoi $aoi > /dev/null 2>&1
    setckpt "$EXP/runs/$w-$aoi-jnt_v3/control/config.json" "$EXP/train/jnt_v3_eloftr.ckpt"
    gpu "$w-$aoi-jnt_v3"
  done
  find "$EXP/renders/$w/P1-fram" "$EXP/renders/$w/P4-nansen-barents" -name "*.tiff" -delete
done
for name in lora_v3 jnt_v3; do
  say "score $name"
  "$LIMOSAT_PY" "$here/step1_score.py" --ref fixmix_pf --arm $name --windows jul,oct --coherent --sic 2>&1 \
    | grep -vi warn | grep -v "^  " | tee "$EXP/scores/${name}_vs_fixmix_pf.txt"
  for w in jul oct; do
    "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_${name}_$w.png" --ref fixmix_pf --arm $name \
      --cases "$here/cases_seasons.json" --aoi R2-north-greenland-pack --aoi P1-fram --aoi P4-nansen-barents \
      > /dev/null 2>&1 || say "FAILED map $name $w"
  done
done
say "V3 DONE"
