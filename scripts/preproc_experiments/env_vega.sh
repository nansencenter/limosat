# Source on Vega before the preprocessing-experiment scripts.
# Preprocessing (make_arms.py) uses the supergluesean env: it is the one Vega env with nansat, torch and s1denoise.
# Matching/composition (limosat) uses the EfficientLoFTR env with the experiment checkout on PYTHONPATH.
export EXP=/Home/seachu/eloftr-preproc-exp
export PREPROC_ENV=/Home/seachu/miniforge3/envs/supergluesean
export PREPROC_PY=$PREPROC_ENV/bin/python
# The preprocessing env needs its own PROJ/GDAL data; set them per call only (the limosat env has its own).
# Faster s1denoise (branch speedup-hv, ~3.7x on HV texture removal) takes precedence over the installed 1.4.0.
# Set S1D_SRC= (empty) to fall back to the installed package.
export S1D_SRC=${S1D_SRC-/Home/seachu/src/sentinel1denoised}
preproc() { PYTHONPATH="${S1D_SRC:+$S1D_SRC:}${PYTHONPATH:-}" \
  PROJ_DATA=$PREPROC_ENV/share/proj PROJ_LIB=$PREPROC_ENV/share/proj GDAL_DATA=$PREPROC_ENV/share/gdal \
  nice "$PREPROC_PY" "$@"; }
export MOD44WPATH=/Data/sat/auxdata/mod44w
export XDG_DATA_HOME=$EXP/xdg            # s1denoise cache
export ARKTALAS_VAE_REPO=$EXP/vae         # production preprocess.py (b91ae1a5) + calibrated_local_ref_global_fixed weights
export LIMOSAT_PY=/Data/sat/seachu/envs/limosat-efficientloftr-rank5-20260904/bin/python
export LIMOSAT_SRC=$EXP/limosat           # checkout of branch preproc-experiments
export OMP_NUM_THREADS=2
# Vega /tmp is a small (2 GB) shared volume: keep temporary files and caches in the experiment folder instead.
export TMPDIR=$EXP/tmp
export MPLCONFIGDIR=$EXP/tmp/mpl
mkdir -p "$MPLCONFIGDIR"
