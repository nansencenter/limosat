"""Stage 2 of the raw-to-drift chain: one raw Sentinel-1 EW GRDM frame -> one physical product (limosat/physical.py).

Physics only, no matcher recipe. Same reading as the production preprocessing (arktalas_vae/preprocess.py) and the
experiment arms (scripts/preproc_experiments/make_arms.py): Nansat sentinel1_l1 calibrated sigma0, 2x2 mean to 80 m,
the GCP geometry of n.resize(0.5) with reprojected GCPs. HV: s1denoise thermal + texture-noise removal from ONE pinned
s1denoise checkout (S1D_SRC, its git commit is recorded and checked against --s1denoise-commit), NERSC coefficients
where they exist, else ESA, recorded per file. Unlike make_arms.py, s1denoise splines keep their upstream degree; only
noise-azimuth blocks too short for any spline (which crash upstream) get a constant.

Also computed and recorded (cheap, no extra correction applied):
  - incidence-angle slopes of HH and HV dB (median per 1-deg bin, weighted line, production land mask): read-time
    recipes can use them or a fixed slope;
  - thermal-banding QC: HV (and HH) dB step across each EW sub-swath boundary over low-backscatter blocks;
  - dB percentiles.

Usage (preprocessing env, S1D_SRC on PYTHONPATH):
  python make_physical.py OUT_DIR FRAME [FRAME ...] [--workers N] [--float32-dir DIR]
FRAME: raw .zip/.SAFE paths, or one .txt listing them. Output OUT_DIR/<scene>.tif (+ .json sidecar = the metadata).
--float32-dir also writes the undecoded float32 dB of a few frames, for the encoding check."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("physical", HERE.parents[1] / "limosat" / "physical.py")
phys = importlib.util.module_from_spec(_spec)
sys.modules["physical"] = phys
_spec.loader.exec_module(phys)

LAND_DILATION_PX = 100     # production runtime mask (preprocess.load_scene_inputs), used only to fit IA slopes
BANDING_STRIP_PX = 12      # ~1 km strips on either side of a sub-swath boundary
BANDING_BLOCK_ROWS = 128   # ~10 km azimuth blocks
BANDING_LOW_DB = -22.0     # HV block median below this = low backscatter (noise floor matters there)
BANDING_MIN_BLOCKS = 8       # boundaries with fewer qualifying blocks are not scored
CREATION = ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "COMPRESS=ZSTD", "ZSTD_LEVEL=9", "PREDICTOR=2",
            "NUM_THREADS=2", "BIGTIFF=IF_SAFER", "INTERLEAVE=BAND"]


def git_commit(path: str | Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty(path: str | Path) -> bool:
    try:
        out = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return True


def code_version() -> dict:
    """Commit of this code: git if this is a checkout, else CODE_VERSION written by the deploy (deploy_vega.sh)."""
    stamp = HERE.parents[1] / "CODE_VERSION"
    if stamp.exists():
        return json.loads(stamp.read_text())
    return {"code_commit": git_commit(HERE), "code_dirty": git_dirty(HERE)}


def sha256(path: str) -> str:
    p = Path(path)
    digest = hashlib.sha256()
    files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file())
    for f in files:
        with open(f, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
    return digest.hexdigest()


def downsample_mean_2x2(arr: np.ndarray) -> np.ndarray:
    """Exactly preprocess._downsample_mean_2x2."""
    from scipy import ndimage as ndi
    kernel = np.full((2, 2), 0.25, dtype=np.float32)
    return ndi.convolve(arr.astype(np.float32), kernel, mode="nearest")[::2, ::2]


def _db(linear):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.where(linear > 0, linear, np.nan))


def fit_ia_slope(db: np.ndarray, ia: np.ndarray, valid: np.ndarray) -> float:
    """Exactly make_arms._fit_ia_slope."""
    ok = valid & np.isfinite(db) & np.isfinite(ia)
    d, a = db[ok][::7], ia[ok][::7]
    if d.size < 10_000:
        return float("nan")
    bins = np.floor(a).astype(int)
    centres, medians, counts = [], [], []
    for b in np.unique(bins):
        sel = bins == b
        if sel.sum() >= 500:
            centres.append(b + 0.5); medians.append(np.median(d[sel])); counts.append(sel.sum())
    if len(centres) < 5:
        return float("nan")
    return float(np.polyfit(centres, medians, 1, w=np.sqrt(counts))[0])


def subswath_boundaries(swath: np.ndarray) -> list[np.ndarray]:
    """Per boundary k|k+1, the first column of swath k+1 in each row (-1 where the row has no such boundary)."""
    rows, cols = swath.shape
    out = []
    for k in range(1, int(swath.max())):
        right = swath == k + 1
        left = swath == k
        first = np.where(right.any(1), right.argmax(1), -1)
        has_left = left.any(1)
        first[~has_left] = -1
        out.append(first)
    return out


def banding(db: np.ndarray, boundaries: list[np.ndarray], low_db: float | None) -> list[dict]:
    """Step (right - left median dB) across each sub-swath boundary, per azimuth block, median over blocks.

    Only blocks whose two strips hold >= 50 % values and (if low_db) whose joint median is below low_db count:
    there the noise floor dominates and a denoising error shows as a step. Natural backscatter has no preferred sign
    at a fixed range position, so over many blocks the median step of a well-denoised frame is near 0."""
    rows, cols = db.shape
    w = BANDING_STRIP_PX
    result = []
    for k, first in enumerate(boundaries):
        steps = []
        for r0 in range(0, rows, BANDING_BLOCK_ROWS):
            sl = slice(r0, min(rows, r0 + BANDING_BLOCK_ROWS))
            c = first[sl]
            c = c[c > 0]
            if c.size < BANDING_BLOCK_ROWS // 2:
                continue
            c0 = int(np.median(c))
            if c0 - w - 2 < 0 or c0 + w + 2 > cols:
                continue
            left = db[sl, c0 - w - 2:c0 - 2]
            right = db[sl, c0 + 2:c0 + w + 2]
            if np.isfinite(left).mean() < 0.5 or np.isfinite(right).mean() < 0.5:
                continue
            ml, mr = np.nanmedian(left), np.nanmedian(right)
            if low_db is not None and np.nanmedian(np.concatenate([left.ravel(), right.ravel()])) > low_db:
                continue
            steps.append(mr - ml)
        result.append({"boundary": f"{k + 1}|{k + 2}", "blocks": len(steps),
                       "step_db": float(np.median(steps)) if steps else None,
                       "step_iqr_db": float(np.subtract(*np.percentile(steps, [75, 25]))) if len(steps) > 3 else None})
    return result


def banding_summary(items: list[dict]) -> float | None:
    values = [abs(i["step_db"]) for i in items if i["step_db"] is not None and i["blocks"] >= BANDING_MIN_BLOCKS]
    return float(max(values)) if values else None


def _safe_splines():
    """Upstream s1denoise fits splines per noise-azimuth block; a block with fewer lines than the spline degree crashes
    scipy (m <= k, seen in short end-of-slice frames). Such blocks get a constant; all others keep upstream fits."""
    import s1denoise.sentinel1image as s1i
    if getattr(s1i, "_physical_patched", False):
        return
    from scipy.interpolate import InterpolatedUnivariateSpline as spline

    def safe(x, y, k=3, **kwargs):
        if np.size(x) > k:
            return spline(x, y, k=k, **kwargs)
        value = float(np.asarray(y, dtype=float).ravel()[0])
        return lambda q, *a, **kw: np.full(np.shape(q), value)

    s1i.InterpolatedUnivariateSpline = safe
    s1i._physical_patched = True


def _percentiles(db, valid):
    v = db[valid & np.isfinite(db)]
    if v.size == 0:
        return []
    v = v[:: max(1, v.size // 2_000_000)]
    return [float(x) for x in np.percentile(v, (0.5, 1, 5, 50, 95, 99, 99.5))]


def write_geotiff(path: Path, bands: list[np.ndarray], gcps, gcp_projection: str, metadata: dict, dtype="uint16"):
    from osgeo import gdal
    rows, cols = bands[0].shape
    tmp = str(path) + ".tmp.tif"
    gtype = {"uint16": gdal.GDT_UInt16, "float32": gdal.GDT_Float32}[dtype]
    options = list(CREATION)
    if dtype == "float32":
        options = [o if not o.startswith("PREDICTOR") else "PREDICTOR=3" for o in options]
    ds = gdal.GetDriverByName("GTiff").Create(tmp, cols, rows, len(bands), gtype, options=options)
    ds.SetGCPs(gcps, gcp_projection)
    ds.SetMetadataItem(phys.TAG, json.dumps(metadata))
    for k, array in enumerate(bands):
        band = ds.GetRasterBand(k + 1)
        band.WriteArray(array)
    names = metadata.get("band_names", [])
    for k, name in enumerate(names):
        ds.GetRasterBand(k + 1).SetDescription(name)
    ds.FlushCache()
    ds = None
    os.replace(tmp, path)


def process(task):
    frame, out_dir, float32_dir, s1d_commit = task
    scene = Path(frame).name.removesuffix(".zip").removesuffix(".SAFE")
    out = Path(out_dir) / f"{scene}.tif"
    if out.exists() and out.with_suffix(".json").exists():
        return scene, "exists", 0.0
    t0 = time.time()
    try:
        from nansat import Nansat
        from scipy import ndimage as ndi
        steps = {}
        n = Nansat(frame, mapper="sentinel1_l1")
        n.reproject_gcps()
        n.vrt.tps = True
        wm_full = n.watermask()[1]
        wm = wm_full[::2, ::2]
        names = {b.get("name") for b in n.bands().values()}
        hh_name = "sigma0_HH" if "sigma0_HH" in names else None
        hv_name = "sigma0_HV" if "sigma0_HV" in names else None
        ia_name = "incidence_angle" if "incidence_angle" in names else None
        if not (hh_name and hv_name and ia_name):
            raise RuntimeError(f"missing calibrated bands: {sorted(n for n in names if n)}")
        hh_full = np.asarray(n[hh_name], dtype=np.float32)
        shape_full = hh_full.shape
        hh = downsample_mean_2x2(hh_full)
        del hh_full
        ia = np.asarray(n[ia_name], dtype=np.float32)[::2, ::2]
        steps["read_calibrate_s"] = time.time() - t0

        t = time.time()
        from s1denoise import Sentinel1Image
        _safe_splines()
        image = Sentinel1Image(frame)
        try:
            full = image.remove_texture_noise("HV", algorithm="NERSC")
            algorithm = "NERSC"
        except Exception as error:  # no NERSC coefficients for this IPF / platform: ESA noise vectors
            algorithm = f"ESA (NERSC failed: {type(error).__name__}: {str(error)[:120]})"
            full = image.remove_texture_noise("HV", algorithm="ESA")
        if full.shape != shape_full:
            raise RuntimeError(f"s1denoise shape {full.shape} != Nansat {shape_full}")
        hv = downsample_mean_2x2(np.asarray(full, dtype=np.float32))
        del full
        swath = image.subswathIndexMap("HV")[::2, ::2]
        ipf = float(image.IPFversion)
        del image
        steps["hv_denoise_s"] = time.time() - t

        t = time.time()
        rows, cols = hh.shape
        ia, wm, swath = ia[:rows, :cols], wm[:rows, :cols], swath[:rows, :cols]
        hh_db, hv_db = _db(hh), _db(hv)
        nodata = ~np.isfinite(hh_db)
        land_production = ndi.maximum_filter(wm, size=LAND_DILATION_PX) >= 2
        valid_fit = ~land_production
        slopes = {"hh": fit_ia_slope(hh_db, ia, valid_fit), "hv": fit_ia_slope(hv_db, ia, valid_fit)}
        bounds = subswath_boundaries(swath)
        band_hv = banding(hv_db, bounds, BANDING_LOW_DB)
        band_hh = banding(hh_db, bounds, None)
        mask = np.where(nodata, phys.MASK_NODATA, np.where(wm >= 2, phys.MASK_LAND, phys.MASK_SEA)).astype(np.uint16)
        steps["derive_s"] = time.time() - t

        t = time.time()
        n.resize(0.5)
        d = Nansat.from_domain(n)
        d.reproject_gcps()
        gcps = d.vrt.dataset.GetGCPs()
        gcp_projection = d.vrt.dataset.GetGCPProjection()
        drows, dcols = d.shape()
        if (drows, dcols) != (rows, cols):  # production crops arrays to the domain shape
            hh, hv, ia, mask = (a[:drows, :dcols] for a in (hh, hv, ia, mask))
            hh_db, hv_db, nodata = hh_db[:drows, :dcols], hv_db[:drows, :dcols], nodata[:drows, :dcols]
        s1d_path = Path(sys.modules["s1denoise"].__file__).resolve().parents[1]
        metadata = {
            "schema": phys.SCHEMA, "scene": scene, "sensor": "Sentinel-1 SAR", "platform": scene[:3],
            "mode": "EW", "product": scene[4:16], "polarisations": ["HH", "HV"], "ipf_version": ipf,
            "raw_input": {"name": Path(frame).name, "sha256": sha256(frame), "size_bytes": Path(frame).stat().st_size},
            "geometry": {"pixel_m": 80, "kind": "gcp_tps", "full_resolution_shape": list(shape_full),
                         "shape": [int(hh.shape[0]), int(hh.shape[1])], "gcps": len(gcps)},
            "encoding": {"db_offset": phys.DB_OFFSET, "db_step": phys.DB_STEP, "ia_step_deg": phys.IA_STEP,
                         "mask": {"sea": phys.MASK_SEA, "land": phys.MASK_LAND, "no_data": phys.MASK_NODATA},
                         "land_source": "MOD44W via Nansat watermask (MOD44WPATH)",
                         "land_source_path": os.environ.get("MOD44WPATH", "")},
            "hh": {"calibration": "Nansat sentinel1_l1 sigma0", "noise_removal": "none"},
            "hv": {"calibration": "s1denoise raw sigma0", "noise_removal": "thermal + texture (Park et al. 2019)",
                   "algorithm": algorithm, "s1denoise_commit": s1d_commit, "s1denoise_path": str(s1d_path),
                   "spline_degree": "upstream (constant only for blocks too short to fit)"},
            "ia_slope_db_per_deg": slopes, "ia_slope_fit": "median dB per 1-deg bin, sqrt(count)-weighted line, "
                                                         "MOD44W land dilated 100 px excluded",
            "banding": {"hv": band_hv, "hh": band_hh, "hv_max_abs_step_db": banding_summary(band_hv),
                        "hh_max_abs_step_db": banding_summary(band_hh), "strip_px": BANDING_STRIP_PX,
                        "block_rows": BANDING_BLOCK_ROWS, "hv_low_db": BANDING_LOW_DB},
            "db_percentiles": {"p": [0.5, 1, 5, 50, 95, 99, 99.5], "hh": _percentiles(hh_db, ~nodata),
                               "hv": _percentiles(hv_db, ~nodata)},
            "processing": {"code": "limosat scripts/raw_to_drift/make_physical.py",
                           **code_version(),
                           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            "band_names": ["sigma0_HH_dB_code", "sigma0_HV_denoised_dB_code", "incidence_angle_code", "mask"],
        }
        write_geotiff(out, [phys.encode_db(hh), phys.encode_db(hv), phys.encode_ia(ia), mask], gcps, gcp_projection,
                      metadata)
        if float32_dir:
            Path(float32_dir).mkdir(parents=True, exist_ok=True)
            write_geotiff(Path(float32_dir) / f"{scene}.tif",
                          [hh_db.astype(np.float32), hv_db.astype(np.float32), ia.astype(np.float32),
                           mask.astype(np.float32)], gcps, gcp_projection, metadata, dtype="float32")
        steps["write_s"] = time.time() - t
        metadata["steps"] = steps
        metadata["seconds"] = time.time() - t0
        metadata["size_bytes"] = out.stat().st_size
        out.with_suffix(".json").write_text(json.dumps(metadata, indent=1))
        return scene, "ok", time.time() - t0
    except Exception as error:
        traceback.print_exc()
        return scene, f"failed: {error}", time.time() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("frames", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--float32-dir")
    p.add_argument("--s1denoise-commit", default="ff0989a",
                   help="refuse to run unless the imported s1denoise checkout is at this commit (prefix)")
    a = p.parse_args()
    frames = a.frames
    if len(frames) == 1 and frames[0].endswith(".txt"):
        frames = [l.strip() for l in Path(frames[0]).read_text().splitlines() if l.strip()]
    import s1denoise
    s1d_root = Path(s1denoise.__file__).resolve().parents[1]
    commit = git_commit(s1d_root)
    if not commit.startswith(a.s1denoise_commit) or git_dirty(s1d_root):
        raise SystemExit(f"s1denoise at {s1d_root} is {commit} (dirty={git_dirty(s1d_root)}), "
                         f"pinned {a.s1denoise_commit}")
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = [(f, a.out_dir, a.float32_dir, commit) for f in frames]
    # multiprocessing.Pool recycles workers safely; ProcessPoolExecutor(max_tasks_per_child) deadlocked on Python 3.11
    # when every worker reached its limit at once (seen at 160/282 = 16 workers x 10 tasks).
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for k, (scene, status, seconds) in enumerate(pool.imap(process, tasks)):
            print(f"{k + 1}/{len(tasks)} {scene} {status} {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
