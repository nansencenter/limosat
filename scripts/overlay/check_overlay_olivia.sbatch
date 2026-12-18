#!/bin/bash -l
#SBATCH --job-name=overlay-check
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
# A new overlay against stored pairs (README, "Pair-store identity"): re-plan a finished chain run with its own code and
# inputs into a scratch run root and pair store, rematch one batch of its primary pairs with the new overlay, and
# compare each product's content_sha256 with the stored product of the same key in the run's shared store.
# Usage: sbatch --output=SCRATCH/check.out check_overlay_olivia.sbatch OVERLAY RUN_ROOT SCRATCH [BATCH_COUNT]
set -euo pipefail
OVERLAY=$1 R=$2 S=$3 BATCHES=${4:-150}
source <(grep "^export" $R/control/submit.env)
export LIMOSAT_OVERLAY=$OVERLAY
mkdir -p $S/outputs $S/store $S/control $S/work
python3 - <<EOF
import json
c = json.load(open("$R/control/config.json"))
c.update(run_id="overlay-check", database="$S/outputs/limosat.sqlite", output_directory="$S/outputs",
         pair_product_directory="$S/work/pair-products", scene_checksums="$S/control/scene-checksums.json",
         pair_store_directory="$S/store")
json.dump(c, open("$S/config.json", "w"), indent=2)
EOF
run() {
  IFS=: read -r -a binds <<< "$LIMOSAT_DATA_BINDS"
  local -a options=(exec --cleanenv --no-home --nv)
  for path in "${binds[@]}"; do options+=(--bind "$path:$path:ro"); done
  apptainer "${options[@]}" --overlay "$LIMOSAT_OVERLAY:ro" \
    --bind "$LIMOSAT_METHOD_ROOT:$LIMOSAT_METHOD_ROOT:ro" \
    --bind "$LIMOSAT_OFFICIAL_REPOSITORY:$LIMOSAT_OFFICIAL_REPOSITORY:ro" \
    --bind "$(dirname $LIMOSAT_CHECKPOINT):$(dirname $LIMOSAT_CHECKPOINT):ro" \
    --bind "$R:$R:ro" --bind "$S:$S" \
    --env PYTHONUSERBASE=/home/apptainer/user_software --env PYTHONDONTWRITEBYTECODE=1 \
    --env PYTHONPATH="$LIMOSAT_METHOD_ROOT" \
    "$LIMOSAT_CONTAINER" "$@"
}
run python -c "import netCDF4, limosat; print('netCDF4', netCDF4.__version__)"
run python -m limosat prepare $S/config.json > $S/prepare.json
run python -m limosat pairs $S/config.json --batch-index 0 --batch-count $BATCHES > $S/pairs.json
python3 - <<EOF
import json, pathlib
new = sorted(pathlib.Path("$S/store").rglob("*.json"))
same = differ = missing = 0
for p in new:
    rel = p.relative_to("$S/store")
    old = pathlib.Path("$LIMOSAT_PAIR_STORE") / rel
    if not old.exists():
        missing += 1; continue
    a, b = json.loads(p.read_text())["content_sha256"], json.loads(old.read_text())["content_sha256"]
    same += a == b; differ += a != b
    if a != b: print("DIFFERS", rel)
print(f"rematched {len(new)}: identical {same}, different {differ}, not in the shared store {missing}")
EOF
