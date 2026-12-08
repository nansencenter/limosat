"""S5 melt-flag groundwork: per-pass image statistics that could tell melt from winter without external data.

For every stitched pass with hh_ia_noclahe (and hvtex_ia_noclahe when present) in passes/<window>/<aoi>/:
  hh_med, hh_iqr        median and inter-quartile range of IA-corrected HH (dB), valid sea pixels
  hh_tex                median local std of HH in 5x5 px windows (dB; speckle + texture)
  hv_med, hv_above      median HV texture-denoised dB and share above the -28 dB floor used by hhhv_snr
  hh_hv_corr            correlation of HH and HV dB on a 4-px Gaussian (shared structure)
Usage: python pass_stats.py WINDOW [WINDOW ...]   -> $EXP/scores/pass_stats.csv (appends windows) and a summary."""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
HH_CODE, HV_CODE = (-33.0, -5.0), (-40.0, -16.0)


def _read(path):
    import rasterio
    with rasterio.open(path) as ds:
        return ds.read(1), ds.read(2)


def one(task):
    from scipy import ndimage as ndi
    window, aoi, pid = task
    base = EXP / "passes" / window / aoi
    code, mask = _read(base / "hh_ia_noclahe" / f"{pid}.tiff")
    valid = (mask < 2) & (code > 0)
    if valid.sum() < 1000:
        return None
    hh = HH_CODE[0] + code.astype(np.float32) * (HH_CODE[1] - HH_CODE[0]) / 255.0
    sub = (slice(None, None, 2), slice(None, None, 2))
    v = hh[valid]
    m = ndi.uniform_filter(np.where(valid, hh, 0), 5); m2 = ndi.uniform_filter(np.where(valid, hh * hh, 0), 5)
    w = ndi.uniform_filter(valid.astype(np.float32), 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(np.maximum(m2 / w - (m / w) ** 2, 0))
    row = dict(window=window, aoi=aoi, pass_id=pid, n=int(valid.sum()), hh_med=float(np.median(v)),
               hh_iqr=float(np.subtract(*np.percentile(v, [75, 25]))),
               hh_tex=float(np.nanmedian(sd[valid & (w > 0.99)][::7])))
    hv_path = base / "hvtex_ia_noclahe" / f"{pid}.tiff"
    if hv_path.exists():
        hcode, _ = _read(hv_path)
        hv = HV_CODE[0] + hcode.astype(np.float32) * (HV_CODE[1] - HV_CODE[0]) / 255.0
        hvv = hv[valid & (hcode > 0)]
        row.update(hv_med=float(np.median(hvv)), hv_above=float(np.mean(hvv > -28.0)))
        a = ndi.gaussian_filter(np.where(valid, hh, np.median(v)), 4)[sub][valid[sub]]
        b = ndi.gaussian_filter(np.where(valid, hv, np.median(hvv)), 4)[sub][valid[sub]]
        row["hh_hv_corr"] = float(np.corrcoef(a, b)[0, 1])
    return row


def main():
    tasks = []
    for window in sys.argv[1:]:
        for aoi_dir in sorted((EXP / "passes" / window).iterdir()):
            for f in sorted((aoi_dir / "hh_ia_noclahe").glob("*.tiff")):
                tasks.append((window, aoi_dir.name, f.stem))
    with ProcessPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, tasks) if r]
    out = EXP / "scores" / "pass_stats.csv"
    keys = ["window", "aoi", "pass_id", "n", "hh_med", "hh_iqr", "hh_tex", "hv_med", "hv_above", "hh_hv_corr"]
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, keys); wr.writeheader(); wr.writerows(rows)
    print(f"{len(rows)} passes -> {out}")
    print(f"{'window':6s} {'aoi':26s} {'n':>3s} " + " ".join(f"{k:>11s}" for k in keys[4:]))
    groups = sorted({(r["window"], r["aoi"]) for r in rows})
    for g in groups:
        rs = [r for r in rows if (r["window"], r["aoi"]) == g]
        cells = []
        for k in keys[4:]:
            vals = np.array([r[k] for r in rs if k in r])
            cells.append(f"{np.median(vals):5.2f}±{np.std(vals):4.2f}" if vals.size else f"{'-':>11s}")
        print(f"{g[0]:6s} {g[1]:26s} {len(rs):3d} " + " ".join(f"{c:>11s}" for c in cells))


if __name__ == "__main__":
    main()
