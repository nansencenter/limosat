#!/usr/bin/env bash
# Check the fast s1denoise branch against installed 1.4.0 on two frames through make_arms (hvtex_ia_noclahe arm).
# Usage: bash s1d_equiv.sh   Log: $EXP/logs/s1d_equiv.log
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/env_vega.sh"
out=$EXP/tmp/s1d_equiv
rm -rf "$out"; mkdir -p "$out"
head -n 2 "$EXP/lists/batch_aug_R2-north-greenland-pack.txt" > "$out/frames.txt"
for v in old new; do
  t0=$(date +%s)
  if [ $v = old ]; then S1D_SRC= ; else S1D_SRC=/Home/seachu/src/sentinel1denoised; fi
  export S1D_SRC
  PYTHONPATH=$LIMOSAT_SRC preproc "$here/make_arms.py" "$out/$v" "$out/frames.txt" --workers 2 --arms hvtex_ia_noclahe
  echo "$v $(( $(date +%s) - t0 )) s"
done
"$LIMOSAT_PY" - "$out" <<'EOF'
import sys, glob, os, numpy as np, rasterio
out = sys.argv[1]
for f in sorted(glob.glob(f"{out}/old/hvtex_ia_noclahe/*.tiff")):
    g = f.replace("/old/", "/new/")
    a = rasterio.open(f).read(1).astype(float); b = rasterio.open(g).read(1).astype(float)
    d = np.abs(a - b)
    print(os.path.basename(f)[:40], "same valid:", bool(((a > 0) == (b > 0)).all()),
          "max |d| code:", d.max(), "p99:", np.percentile(d, 99), "share differing:", round(float((d > 0).mean()), 5))
EOF
