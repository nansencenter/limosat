#!/bin/bash -l
#SBATCH --job-name=s1-physical-month
#SBATCH --partition=small
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
# Rolling raw -> physical products for one month, then the next month of MONTHS_FILE:
#   1. download the month's scenes (MISSING_DIR/<YYYY>_<MM>.txt) from ASF into STAGE/<YYYY>/<MM>;
#   2. pre-stage their AUX_CAL files, then submit the conversion array (olivia_array.sbatch, products to
#      PRODUCTS/<YYYY>/<MM>) and, after it, a clean-up job that deletes each staged zip whose product exists;
#   3. submit this job for the next month (downloads run one month at a time; conversion overlaps the next download).
# Usage: CODE=DIR ROOT=DIR sbatch --account=A --output=ROOT/logs/%x-%j.out --export=ALL,CODE,ROOT \
#            month_pipeline.sbatch MONTHS_FILE INDEX
#   ROOT holds lists/missing_raw/, raw_stage/, products/, chunks/, logs/; MONTHS_FILE lists YYYY_MM lines.
set -euo pipefail
: "${CODE:?}" "${ROOT:?}"
months=$1 index=$2
month=$(sed -n "$((index + 1))p" "$months")
[[ -n $month ]] || { echo "no month at index $index: done"; exit 0; }
yyyy=${month%_*} mm=${month#*_}
stage=$ROOT/raw_stage/$yyyy/$mm products=$ROOT/products/$yyyy/$mm chunks=$ROOT/chunks/$month
account=${SLURM_JOB_ACCOUNT:-nn9878k}
echo "== $(date +%F_%T) $month: download"
bash "$CODE/scripts/physical/fetch_asf.sh" "$ROOT/lists/missing_raw/$month.txt" "$stage" 16

mkdir -p "$chunks" "$products"
rm -f "$chunks"/chunk_*
ls "$stage"/*.zip > "$chunks/all.txt"
split -d -a 4 -l 320 --additional-suffix=.txt "$chunks/all.txt" "$chunks/chunk_"
n=$(ls "$chunks"/chunk_*.txt | wc -l)
for f in "$chunks"/chunk_*.txt; do echo "$products" > "${f%.txt}.out"; done
echo "== $(date +%F_%T) $month: AUX_CAL, then $n conversion tasks"
P=/cluster/projects/nn9878k/seachu
PYTHONPATH=$P/src/sentinel1denoised-ff0989a XDG_DATA_HOME=$P/s1denoise-aux \
  $P/envs/arktalas_vae_s1denoise_v3/bin/python "$CODE/scripts/physical/make_physical.py" /tmp/unused \
  "$chunks/all.txt" --prestage-only
convert=$(sbatch --parsable --account="$account" --array="0-$((n - 1))" --export=ALL,CODE \
  --output="$ROOT/logs/%x-%A_%a.out" "$CODE/scripts/physical/olivia_array.sbatch" "$chunks")
sbatch --account="$account" --dependency="afterany:$convert" --partition=small --cpus-per-task=1 --mem=4G \
  --time=01:00:00 --job-name=s1-physical-clean --output="$ROOT/logs/%x-%j.out" --wrap "
    kept=0; for z in $stage/*.zip; do b=\$(basename \$z .zip)
      if [[ -s $products/\$b.tif && -s $products/\$b.json ]]; then rm -f \$z; else kept=\$((kept + 1)); echo \"no product: \$b\"; fi
    done; echo \"$month: zips without a product kept: \$kept\""
echo "== $(date +%F_%T) $month: next month"
sbatch --account="$account" --export=ALL,CODE,ROOT --output="$ROOT/logs/%x-%j.out" \
  "$CODE/scripts/physical/month_pipeline.sbatch" "$months" $((index + 1))
