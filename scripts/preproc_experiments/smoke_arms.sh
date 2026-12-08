#!/usr/bin/env bash
# Make every default arm for a few raw frames in a scratch directory and render comparison panels.
# Usage: smoke_arms.sh SCRATCH_DIR FIGURE_DIR FRAME [FRAME ...]
set -uo pipefail
source "$(dirname "$0")/env_vega.sh"
scratch=$1; figures=$2; shift 2
rm -rf "$scratch"; mkdir -p "$figures"
preproc "$EXP/code/make_arms.py" "$scratch" "$@" --workers "${WORKERS:-2}" > "$scratch.log" 2>&1
grep -E "^[0-9]+/[0-9]+ " "$scratch.log"
for f in "$scratch"/stats/*.json; do
  "$LIMOSAT_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['scene'][17:32], 'IA slopes', {k: round(v, 3) for k, v in d['ia_slopes_db_per_deg'].items()}, 'hvtex dB pct', [round(x, 1) for x in d['db_percentiles'].get('hvtex', [])])" "$f"
done
for f in "$scratch"/stats/*.json; do
  scene=$(basename "$f" .json)
  nice "$LIMOSAT_PY" "$EXP/code/panels.py" "$scratch" "$scene" "$figures/arms_${scene:17:15}.png"
done
