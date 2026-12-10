#!/usr/bin/env bash
# Round 4 (10 Dec early morning): no training. curve.py showed v2 moved the whole coarse similarity scale down by ~5, so
# the production threshold 25 cut its matches; at a lower threshold it beats fixmix on both counts (validation cells:
# fixmix t=25 recall 0.45 / water 0.03; jnt_v2 t=20 0.59 / 0.01, t=22.5 0.54 / 0.00; lora_v2 t=20 0.54 / 0.01).
# Runs = the v2 models with matcher.coarse_threshold (new limosat MatcherConfig field). Log: $EXP/logs/overnight_v4.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
export PYTHONPATH=$LIMOSAT_SRC:$here${PYTHONPATH:+:$PYTHONPATH}
AOIS="R2-north-greenland-pack P1-fram P4-nansen-barents"
say() { echo "== $(date +%T) $*"; }
clone() {  # FROM_RUN TO_RUN THRESHOLD
  local from=$1 to=$2
  mkdir -p "$EXP/runs/$to/control" "$EXP/runs/$to/logs"
  for f in catalogue.json scene-checksums.json config.json; do
    sed "s#/runs/$from/#/runs/$to/#g; s#\"$from\"#\"$to\"#g" "$EXP/runs/$from/control/$f" > "$EXP/runs/$to/control/$f"
  done
  "$LIMOSAT_PY" - "$EXP/runs/$to/control/config.json" "$3" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["matcher"]["coarse_threshold"] = float(sys.argv[2])
json.dump(c, open(sys.argv[1], "w"), indent=1, sort_keys=True)
EOF
}
gpu() {
  say "GPU $1"
  if timeout 3h bash "$here/run_arm.sh" "$1" 4; then
    "$LIMOSAT_PY" "$here/compact_run.py" "$1" > /dev/null 2>&1; tail -n 1 "$EXP/runs/$1/logs/timing.txt"
  else say "FAILED GPU $1"; fi
}
for w in jul oct; do
  say "render jnt_v2 $w (deleted after round 2)"
  "$LIMOSAT_PY" "$here/train_joint.py" render --name jnt_v2 --windows $w 2>&1 | grep -vi warn
  for aoi in $AOIS; do
    clone "$w-$aoi-jnt_v2" "$w-$aoi-jnt_v2t20" 20; gpu "$w-$aoi-jnt_v2t20"
    clone "$w-$aoi-jnt_v2" "$w-$aoi-jnt_v2t22" 22.5; gpu "$w-$aoi-jnt_v2t22"
    clone "$w-$aoi-lora_v2" "$w-$aoi-lora_v2t20" 20; gpu "$w-$aoi-lora_v2t20"
  done
  find "$EXP/renders/$w/P1-fram" "$EXP/renders/$w/P4-nansen-barents" -name "*.tiff" -delete
done
for name in jnt_v2t20 jnt_v2t22 lora_v2t20; do
  say "score $name"
  "$LIMOSAT_PY" "$here/step1_score.py" --ref fixmix_pf --arm $name --windows jul,oct --coherent --sic 2>&1 \
    | grep -vi warn | grep -v "^  " | tee "$EXP/scores/${name}_vs_fixmix_pf.txt"
  for w in jul oct; do
    "$LIMOSAT_PY" "$here/spatial_gain.py" $w "$EXP/tmp/spatial_${name}_$w.png" --ref fixmix_pf --arm $name \
      --cases "$here/cases_seasons.json" --aoi R2-north-greenland-pack --aoi P1-fram --aoi P4-nansen-barents \
      > /dev/null 2>&1 || say "FAILED map $name $w"
  done
done
say "V4 DONE"
