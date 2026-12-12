#!/bin/bash -l
#SBATCH --job-name=s1-physical-v2
#SBATCH --account=nn9878k
#SBATCH --partition=small
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --output=/cluster/work/projects/nn9878k/seachu/s1_physical_v2/logs/%x-%A_%a.out
#SBATCH --error=/cluster/work/projects/nn9878k/seachu/s1_physical_v2/logs/%x-%A_%a.out
# Physical product v2 (limosat branch physical-product) for a list of raw EW zips read straight from NIRD.
# Usage: CODE=DIR sbatch --export=ALL,CODE --array=0-N olivia_array.sbatch CHUNK_DIR [PRESTAGE]
#   CHUNK_DIR holds chunk_<NNNN>.txt (frame paths) + chunk_<NNNN>.out (output dir); array index = NNNN.
#   PRESTAGE=1: download the AUX_CAL files for every frame of every chunk and exit (run once, alone, before the array).
set -euo pipefail
P=/cluster/projects/nn9878k/seachu
CODE=${CODE:?set CODE to a deployed limosat checkout (git archive + CODE_VERSION)}
PY=$P/envs/arktalas_vae_s1denoise_v3/bin/python
export PYTHONPATH=$P/src/sentinel1denoised-ff0989a
export XDG_DATA_HOME=$P/s1denoise-aux
export MOD44WPATH=/nird/datapeak/NS2993K/seachu/auxdata/mod44w
export GDAL_VRT_RAWRASTERBAND_ALLOWED_SOURCE=ALL
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GDAL_NUM_THREADS=1
CHUNKS=$1
echo "== $(date +%F_%T) $(hostname) code $(cat $CODE/CODE_VERSION | cut -c1-40) chunk ${SLURM_ARRAY_TASK_ID:-all}"
if [[ "${2:-0}" == 1 ]]; then
  cat $CHUNKS/chunk_*.txt > $CHUNKS/all_frames.txt
  $PY $CODE/scripts/physical/make_physical.py /tmp/unused $CHUNKS/all_frames.txt --prestage-only
  ls $XDG_DATA_HOME/.s1denoise | wc -l
  exit 0
fi
id=$(printf %04d "$SLURM_ARRAY_TASK_ID")
out=$(cat $CHUNKS/chunk_$id.out)
mkdir -p "$out"
$PY $CODE/scripts/physical/make_physical.py "$out" $CHUNKS/chunk_$id.txt --workers $SLURM_CPUS_PER_TASK
echo "== $(date +%F_%T) done: ok $(ls $out/*.tif 2>/dev/null | wc -l) in $out"
