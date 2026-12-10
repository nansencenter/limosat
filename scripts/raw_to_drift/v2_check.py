"""Check v2 physical products (Nansat-free writer, raw HV + NESZ) against v1 products of the same frames.

For each frame present in both directories: shape, geometry (TPS pixel -> EPSG:3413 on a 64 px grid), HH code
difference, incidence angle, land / no-data agreement, border-noise pixels, and HV after read-time NERSC texture
denoising (80 m) against v1 HV (NERSC texture at 40 m). Prints one JSON line per frame and a summary.

Usage: python v2_check.py V1_DIR V2_DIR [OUT_JSON]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from limosat import physical  # noqa: E402


def lattice_xy(ds, step=64):
    rows, cols = ds.RasterYSize, ds.RasterXSize
    r, c = np.meshgrid(np.arange(0, rows, step) + 0.5, np.arange(0, cols, step) + 0.5, indexing="ij")
    tr = gdal.Transformer(ds, None, ["METHOD=GCP_TPS", "DST_SRS=EPSG:3413"])
    pts, ok = tr.TransformPoints(0, np.column_stack([c.ravel(), r.ravel()]).tolist())
    return np.array(pts)[:, :2]


def main():
    v1_dir, v2_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_json = sys.argv[3] if len(sys.argv) > 3 else None
    rows = []
    for p2 in sorted(v2_dir.glob("*.tif")):
        p1 = v1_dir / p2.name
        if not p1.exists():
            continue
        a, b = physical.read_frame.__wrapped__(str(p1)), physical.read_frame.__wrapped__(str(p2))
        d1, d2 = gdal.Open(str(p1)), gdal.Open(str(p2))
        res = {"scene": p2.stem[:33], "ipf": b.metadata["ipf_version"], "shape_equal": a.hh_db.shape == b.hh_db.shape}
        r = min(a.hh_db.shape[0], b.hh_db.shape[0]); c = min(a.hh_db.shape[1], b.hh_db.shape[1])
        xy1, xy2 = lattice_xy(d1), lattice_xy(d2)
        if xy1.shape == xy2.shape:
            dist = np.hypot(*(xy1 - xy2).T)
            res["geometry_m"] = {"median": float(np.median(dist)), "max": float(dist.max())}
        both = a.data[:r, :c] & b.data[:r, :c]
        dh = (b.hh_db[:r, :c] - a.hh_db[:r, :c])[both]
        dh = dh[np.isfinite(dh)]
        res["hh_db_diff"] = {"p50_abs": float(np.median(np.abs(dh))), "p99_abs": float(np.percentile(np.abs(dh), 99)),
                             "max_abs": float(np.abs(dh).max())}
        res["ia_max_abs_deg"] = float(np.abs(b.ia_deg[:r, :c] - a.ia_deg[:r, :c])[both].max())
        m1, m2 = a.mask[:r, :c], b.mask[:r, :c]
        res["nodata_agree"] = float(np.mean((m1 == 255) == (m2 == 255)))
        land_ok = (m1 != 255) & (m2 != 255)
        res["land_agree"] = float(np.mean((m1[land_ok] == 2) == (m2[land_ok] == 2)))
        res["border_px"] = int((m2 == physical.MASK_BORDER).sum())
        res["border_share_of_data"] = float(np.mean(m2[m2 != 255] == physical.MASK_BORDER))
        if b.nesz_db is not None and b.nesz_db.get("nersc") is not None:
            lin = physical.hv_denoised(physical.db_to_linear(b.hv_db), physical.db_to_linear(b.nesz_db["nersc"]),
                                       "nersc_texture", valid=b.data)
            with np.errstate(divide="ignore", invalid="ignore"):
                hv2 = np.where(lin > 0, 10 * np.log10(lin), np.nan)
            sea = both & (m1 == 0) & (m2 == 0)
            dv = (hv2[:r, :c] - a.hv_db[:r, :c])[sea]
            dv = dv[np.isfinite(dv)]
            res["hv_nersc_texture80_vs_v1"] = {"median": float(np.median(dv)), "p50_abs": float(np.median(np.abs(dv))),
                                               "p95_abs": float(np.percentile(np.abs(dv), 95))}
        res["v2_seconds"] = b.metadata.get("seconds")
        res["v2_steps"] = {k: round(v, 1) for k, v in b.metadata.get("steps", {}).items()}
        res["size_mb"] = round(p2.stat().st_size / 1e6, 1)
        rows.append(res)
        print(json.dumps(res), flush=True)
    if out_json:
        Path(out_json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
