"""Preprocessing experiment, step 1 (CPU, Vega): one raw Sentinel-1 EW GRDM frame -> one 2-band GeoTIFF per arm.

Every arm shares the production chain except the signal in band 1: calibrated sigma0 (Nansat sentinel1_l1),
2x2 mean to 80 m, the same GCP geometry (n.resize(0.5)), the same band-2 mask, uint8, then CLAHE 2.0 / 64 px
(the production post-VAE step). Arms:
  vae       production recipe (calibrated_local_ref_global_fixed: VAE mu[:,0], fixed range, CLAHE 2.0)
  vae_hvtex the same VAE fed with HV after thermal + texture-noise removal (hvtex below)
  hh        10 log10 sigma0_HH, fixed dB range (no incidence-angle correction: the control for hh_ia)
  hh_ia     HH dB corrected to 35 deg incidence with the scene's own fitted slope (smoke test: -0.30 dB/deg in
            January pack, -0.16 in August; -0.22 if the fit fails)
  hh_ia_noclahe  hh_ia with the fixed dB stretch only, no CLAHE: CLAHE (5 km tiles) already flattens most of the
            across-swath gradient, so this is where the incidence correction itself carries the normalisation
  hh_ia_lee hh_ia after a 5x5 Lee speckle filter (linear sigma0, ENL 10 after the 2x2 mean): summer HH has low SNR
  hvden_ia  ESA-denoised HV dB corrected to 35 deg with the scene's fitted slope (fit: median dB per 1-deg bin,
            count-weighted line). Optional: keeps a sub-swath step in summer that hvtex_ia removes
  hvtex_ia  HV after s1denoise thermal + texture-noise removal (NERSC coefficients, Park et al. 2019 "Method2":
            SNR-weighted smoothing that suppresses the residual sub-swath noise texture), IA-corrected as hvden_ia
  hv        raw HV dB (noise floor included); diagnostic only, not in the default arms
The VAE functions are imported from arktalas_vae/preprocess.py (ARKTALAS_VAE_REPO), so the vae arm is the production
code path; step 0 checks it reproduces the staged production scenes. A stats JSON per frame records dB percentiles
(used once to fix the dB ranges for all scenes and both seasons).

Usage: python make_arms.py OUT_ROOT FRAME [FRAME ...] [--arms vae,hh,...] [--workers N]
Output: OUT_ROOT/<arm>/<scene>.tiff, OUT_ROOT/stats/<scene>.json"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARMS = ("vae", "vae_hvtex", "hh", "hh_ia", "hh_ia_noclahe", "hh_ia_lee", "hvtex_ia")
OPTIONAL_ARMS = ("hv", "hvden_ia", "hh_grad", "hhhv_snr", "hh_ia_ml", "hvtex_ia_noclahe", "fixmix_pf")
# fixmix_pf (9 Dec 2026): the committed HH+HV recipe, per frame. Best T3 setting fus_nogate_gauss1_tile160 (8 Dec),
# which was rendered per stitched pass; here every step runs on the frame before export:
#   IA-corrected HH dB (clipped -33..-5) and IA-corrected texture-denoised HV dB (clipped -40..-16, no-data = -40),
#   each smoothed with a valid-pixel-normalised Gaussian (sigma 1 px = 80 m), scaled to 0..1 on those fixed ranges,
#   blended with a fixed HV weight 0.5 everywhere (no SNR gate), uint8, CLAHE clip 2 on ~160 px tiles.
FIXMIX = dict(hv_weight=0.5, sigma_px=1.0, clahe_clip=2.0, clahe_tile_px=160,
              hh_range=(-33.0, -5.0), hv_range=(-40.0, -16.0))
# Summer arms (8 Dec 2026). hh_grad: magnitude of the gradient of Lee-filtered, smoothed, IA-corrected HH dB, sqrt-scaled - edges of
# floes and leads without absolute brightness, so a melt-freeze change of backscatter level or contrast sign between
# the two dates does not change the image (dropped after the smoke test: speckle still dominates in melt).
# hh_ia_ml: hh_ia after a 3x3 boxcar multilook of linear HH (~9x more looks, ~240 m detail) - less speckle at the
# scale ELoFTR's 8-pixel coarse cells see. hhhv_snr: IA-corrected HH and texture-denoised HV blended per pixel by the
# HV signal above an assumed EW noise floor (weight 0 at <= -28 dB, 0.5 at >= -22 dB, on 4-pixel-smoothed HV).
GRAD_SIGMA_PX, GRAD_FULL_DB_PER_PX = 2.0, 1.5
HV_FLOOR_DB, HV_RAMP_DB, HV_MAX_WEIGHT = -28.0, 6.0, 0.5
IA_REFERENCE_DEG = 35.0
HH_SLOPE_DB_PER_DEG = -0.22
# Production recipe (arktalas-deployment configs/preprocess_recipe_calibrated_local_ref_global_fixed.env).
VAE_RECIPE = dict(weights="weights/calibrated_local_ref_global_fixed_best.pth",
                  norm="data/calibrated_local_ref_global_fixed_norm_64.npz", grid=64, layers=2, hidden=24,
                  lo=-1.4830764532089233, hi=1.2564970254898071, clahe_clip=2.0)
# dB ranges for the single-polarisation arms, one range per arm for every scene (pairs stay comparable in time).
# From the 0.5-99.5 % dB percentiles of three smoke-test frames (Jan pack, Aug pack, Aug Fram), with margin;
# step 0 re-checks them on the pooled stats of all case frames before the arms are made.
DB_RANGE = {"hh": (-33.0, -5.0), "hh_ia": (-33.0, -5.0), "hh_ia_noclahe": (-33.0, -5.0), "hh_ia_lee": (-33.0, -5.0), "hh_ia_ml": (-33.0, -5.0), "hv": (-35.0, -16.0),
            "hvden_ia": (-46.0, -16.0), "hvtex_ia": (-40.0, -16.0), "hvtex_ia_noclahe": (-40.0, -16.0)}

_state = {}


def _init(repo: str, db_range: dict):
    sys.path.insert(0, repo)
    os.environ.setdefault("MOD44WPATH", str(Path(repo) / "data" / "MOD44W"))
    import torch
    torch.set_num_threads(2)
    import preprocess as pp  # arktalas_vae, the production version (Olivia/Vega preprocess.py b91ae1a5)
    pp._creation_opts[:] = ["COMPRESS=LZW", "TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "NUM_THREADS=1"]
    model, xmean, xstd = pp.load_vae_model(
        str(Path(repo) / VAE_RECIPE["weights"]), grid_size=VAE_RECIPE["grid"], n_layers=VAE_RECIPE["layers"],
        hidden_size=VAE_RECIPE["hidden"], device="cpu", norm_file=str(Path(repo) / VAE_RECIPE["norm"]))
    _state.update(pp=pp, model=model, xmean=xmean, xstd=xstd, db_range=db_range)


def _db(linear: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(np.where(linear > 0, linear, np.nan))


def _fit_ia_slope(db: np.ndarray, ia: np.ndarray, valid: np.ndarray) -> float:
    """Robust dB-vs-incidence slope of one scene: median dB per 1-deg bin, count-weighted least squares."""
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


def _db_uint8(db: np.ndarray, lo: float, hi: float, clahe=None) -> np.ndarray:
    scaled = np.where(np.isfinite(db), (db - lo) * 255.0 / (hi - lo), 0.0)
    image = np.clip(scaled, 0, 255).astype(np.uint8)
    return image if clahe is None else clahe.apply(image)


def _fixmix(hh_ia_db: np.ndarray, hv_ia_db: np.ndarray, valid: np.ndarray, cv2) -> np.ndarray:
    """The fixmix image (see FIXMIX) from IA-corrected HH and HV dB on one frame; 0 outside valid."""
    from scipy import ndimage as ndi
    f = FIXMIX
    (lo_h, hi_h), (lo_v, hi_v) = f["hh_range"], f["hv_range"]
    hh = np.clip(np.nan_to_num(hh_ia_db, nan=lo_h), lo_h, hi_h)
    hv = np.clip(np.nan_to_num(hv_ia_db, nan=lo_v), lo_v, hi_v)
    w = valid.astype(np.float32)
    den = np.maximum(ndi.gaussian_filter(w, f["sigma_px"]), 1e-6)

    def smooth(x):
        return ndi.gaussian_filter(np.where(valid, x, 0.0).astype(np.float32), f["sigma_px"]) / den

    a = np.clip((smooth(hh) - lo_h) / (hi_h - lo_h), 0, 1)
    b = np.clip((smooth(hv) - lo_v) / (hi_v - lo_v), 0, 1)
    x = (1.0 - f["hv_weight"]) * a + f["hv_weight"] * b
    image = np.where(valid, np.clip(x * 255.0, 0, 255), 0).astype(np.uint8)
    rows, cols = image.shape
    grid = (max(1, round(cols / f["clahe_tile_px"])), max(1, round(rows / f["clahe_tile_px"])))
    image = cv2.createCLAHE(clipLimit=f["clahe_clip"], tileGridSize=grid).apply(image)
    return np.where(valid, image, 0).astype(np.uint8)


def _patch_s1denoise_scalloping():
    """s1denoise fits a k=1 spline to each noise-azimuth block; a block with a single line (seen in short end-of-slice
    frames) makes scipy fail (m>k). Use a constant for such blocks; every other block is fitted exactly as before."""
    import s1denoise.sentinel1image as s1i
    if getattr(s1i, "_preproc_patched", False):
        return
    from scipy.interpolate import InterpolatedUnivariateSpline as spline

    def safe(x, y, k=1, **kwargs):
        if np.size(x) > k:
            return spline(x, y, k=k, **kwargs)
        value = float(np.asarray(y, dtype=float).ravel()[0])
        return lambda q: np.full(np.shape(q), value)

    s1i.InterpolatedUnivariateSpline = safe
    s1i._preproc_patched = True


def _lee(linear: np.ndarray, size: int = 5, enl: float = 10.0) -> np.ndarray:
    from scipy import ndimage as ndi
    x = np.where(np.isfinite(linear), linear, 0.0).astype(np.float32)
    mean = ndi.uniform_filter(x, size)
    variance = np.maximum(ndi.uniform_filter(x * x, size) - mean * mean, 0.0)
    cu2 = 1.0 / enl
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.clip((variance - cu2 * mean * mean) / (variance * (1.0 + cu2)), 0.0, 1.0)
    return np.where(np.isfinite(linear), mean + np.nan_to_num(k) * (x - mean), np.nan)


def _percentiles(linear: np.ndarray, valid: np.ndarray) -> list[float]:
    values = linear[valid & np.isfinite(linear) & (linear > 0)]
    if values.size == 0:
        return []
    values = values[:: max(1, values.size // 2_000_000)]
    return [float(v) for v in np.percentile(10.0 * np.log10(values), (0.5, 1, 5, 50, 95, 99, 99.5))]


def process(task):
    frame, out_root, arms = task
    pp, model = _state["pp"], _state["model"]
    scene = pp.scene_stem(frame)
    outputs = {arm: Path(out_root) / arm / f"{scene}.tiff" for arm in arms}
    if all(path.exists() for path in outputs.values()):
        return scene, "exists", 0.0
    start = time.time()
    try:
        from nansat import Nansat
        from scipy import ndimage as ndi
        n = Nansat(frame, mapper="sentinel1_l1")
        n.reproject_gcps()
        n.vrt.tps = True
        wm = ndi.maximum_filter(n.watermask()[1][::2, ::2], size=100)
        hh_band, hv_band, ia_band = pp._select_calibrated_input_bands(n, frame)
        hh_full = np.asarray(n[hh_band], dtype=np.float32)
        hv_full = np.asarray(n[hv_band], dtype=np.float32)
        ia = np.asarray(n[ia_band], dtype=np.float32)[::2, ::2]
        hh, hv = pp._downsample_mean_2x2(hh_full), pp._downsample_mean_2x2(hv_full)
        del hh_full
        hvden = None
        if "hvden_ia" in arms:
            hvden = pp._downsample_mean_2x2(pp.apply_hv_thermal_denoising(hv_full, frame, mode="auto"))
        hvtex = None
        steps = {"read_calibrate_s": time.time() - start}
        t_step = time.time()
        if {"vae_hvtex", "hvtex_ia", "hhhv_snr", "hvtex_ia_noclahe", "fixmix_pf"} & set(arms):
            Sentinel1Image = pp._load_s1denoise_class()
            _patch_s1denoise_scalloping()
            image = Sentinel1Image(frame)
            try:
                full = image.remove_texture_noise("HV", algorithm="NERSC")
                _state["hvtex_algorithm"] = "NERSC"
            except Exception:  # no NERSC coefficients for this IPF: ESA noise vectors
                full = image.remove_texture_noise("HV", algorithm="ESA")
                _state["hvtex_algorithm"] = "ESA"
            hvtex = pp._downsample_mean_2x2(np.asarray(full, dtype=np.float32))
            del image, full
        del hv_full
        steps["hv_denoise_s"] = time.time() - t_step
        runtime_wm = wm  # production exports the dilated MOD44W watermask as band 2
        try:
            n.resize(0.5)
        except Exception:
            pass
        valid = wm < 2
        hh_db = _db(hh)
        slopes = {"hh_fitted": _fit_ia_slope(hh_db, ia, valid),
                  "hvden_fitted": _fit_ia_slope(_db(hvden), ia, valid) if hvden is not None else float("nan"),
                  "hvtex_fitted": _fit_ia_slope(_db(hvtex), ia, valid) if hvtex is not None else float("nan")}
        hh_slope = slopes["hh_fitted"] if np.isfinite(slopes["hh_fitted"]) else HH_SLOPE_DB_PER_DEG
        clahe = pp.cv2.createCLAHE(clipLimit=VAE_RECIPE["clahe_clip"], tileGridSize=(VAE_RECIPE["grid"],) * 2)
        images, extra = {}, {}
        for arm in arms:
            t_arm = time.time()
            if arm in ("vae", "vae_hvtex"):
                images[arm] = pp.infer_scene_uint8(
                    sar_hh=hh, sar_hv=hv if arm == "vae" else hvtex, ia=ia, wm=wm, vae=model,
                    xmean=_state["xmean"], xstd=_state["xstd"], export_scaling_mode="fixed_range",
                    fixed_export_lo=VAE_RECIPE["lo"], fixed_export_hi=VAE_RECIPE["hi"], post_vae_clahe=True,
                    clahe_clip_limit=VAE_RECIPE["clahe_clip"], clahe_grid_size=VAE_RECIPE["grid"])
            else:
                if arm == "hh":
                    db = hh_db
                elif arm in ("hh_ia", "hh_ia_noclahe"):
                    db = hh_db - hh_slope * (ia - IA_REFERENCE_DEG)
                elif arm == "hh_ia_ml":
                    db = _db(ndi.uniform_filter(np.nan_to_num(hh, nan=0.0), 3)) - hh_slope * (ia - IA_REFERENCE_DEG)
                    db = np.where(np.isfinite(hh), db, np.nan)
                elif arm == "hh_ia_lee":
                    db = _db(_lee(hh)) - hh_slope * (ia - IA_REFERENCE_DEG)
                elif arm == "hvden_ia":
                    slope = slopes["hvden_fitted"] if np.isfinite(slopes["hvden_fitted"]) else 0.0
                    db = _db(hvden) - slope * (ia - IA_REFERENCE_DEG)
                elif arm in ("hvtex_ia", "hvtex_ia_noclahe"):  # _noclahe: T3 sweep cache (dB code, 0.094 dB steps)
                    slope = slopes["hvtex_fitted"] if np.isfinite(slopes["hvtex_fitted"]) else 0.0
                    db = _db(hvtex) - slope * (ia - IA_REFERENCE_DEG)
                elif arm == "hh_grad":   # on Lee-filtered HH: unfiltered speckle turns into random edge loops
                    hh_ia_db = _db(_lee(hh)) - hh_slope * (ia - IA_REFERENCE_DEG)
                    ok = np.isfinite(hh_ia_db)
                    filled = np.where(ok, hh_ia_db, np.nanmedian(hh_ia_db[valid & ok]) if (valid & ok).any() else 0.0)
                    g = ndi.gaussian_gradient_magnitude(filled.astype(np.float32), GRAD_SIGMA_PX)
                    g = np.where(ok, np.sqrt(np.clip(g / GRAD_FULL_DB_PER_PX, 0.0, 1.0)), np.nan)
                    images[arm] = _db_uint8(g, 0.0, 1.0, None)
                    steps[f"arm_{arm}_s"] = time.time() - t_arm
                    continue
                elif arm == "fixmix_pf":
                    slope = slopes["hvtex_fitted"] if np.isfinite(slopes["hvtex_fitted"]) else 0.0
                    images[arm] = _fixmix(hh_db - hh_slope * (ia - IA_REFERENCE_DEG),
                                          _db(hvtex) - slope * (ia - IA_REFERENCE_DEG),
                                          np.isfinite(hh_db), pp.cv2)
                    steps[f"arm_{arm}_s"] = time.time() - t_arm
                    continue
                elif arm == "hhhv_snr":
                    hh_ia_db = hh_db - hh_slope * (ia - IA_REFERENCE_DEG)
                    slope = slopes["hvtex_fitted"] if np.isfinite(slopes["hvtex_fitted"]) else 0.0
                    hv_db = _db(hvtex) - slope * (ia - IA_REFERENCE_DEG)
                    lo_h, hi_h = DB_RANGE["hh_ia"]; lo_v, hi_v = DB_RANGE["hvtex_ia"]
                    a_ = np.clip((hh_ia_db - lo_h) / (hi_h - lo_h), 0, 1); b_ = np.clip((hv_db - lo_v) / (hi_v - lo_v), 0, 1)
                    hv_smooth = ndi.gaussian_filter(np.nan_to_num(hv_db, nan=HV_FLOOR_DB - HV_RAMP_DB).astype(np.float32), 4)
                    w = HV_MAX_WEIGHT * np.clip((hv_smooth - HV_FLOOR_DB) / HV_RAMP_DB, 0, 1)
                    fused = np.where(np.isfinite(hh_ia_db), (1 - w) * a_ + w * np.nan_to_num(b_, nan=0.0), np.nan)
                    images[arm] = _db_uint8(fused, 0.0, 1.0, clahe)
                    extra["hv_weight_mean"] = float(np.nanmean(np.where(valid, w, np.nan)))
                    steps[f"arm_{arm}_s"] = time.time() - t_arm
                    continue
                else:  # hv
                    db = _db(hv)
                images[arm] = _db_uint8(db, *_state["db_range"][arm], None if arm.endswith("noclahe") else clahe)
            steps[f"arm_{arm}_s"] = time.time() - t_arm
        t_step = time.time()
        for arm, image in images.items():
            outputs[arm].parent.mkdir(parents=True, exist_ok=True)
            arm_wm = runtime_wm
            if arm == "fixmix_pf":
                # The frame's no-data border (HH sigma0 = 0) is band-2 'valid' in the production mask, so the matcher
                # matched the zero strips of two passes edge-to-edge (seen in Barents, 9 Dec). Mark it invalid.
                bad = ~np.isfinite(hh_db)
                arm_wm = np.array(runtime_wm, copy=True)
                r, c = min(bad.shape[0], arm_wm.shape[0]), min(bad.shape[1], arm_wm.shape[1])
                arm_wm[:r, :c][bad[:r, :c]] = 255
            pp.export_scene_uint8(n=n, fused_uint8=image, wm=arm_wm, ofile=str(outputs[arm]), export_mask_band=True)
        steps["export_all_s"] = time.time() - t_step
        stats = {"scene": scene, "frame": frame, "seconds": time.time() - start, "steps": steps, "ia_slopes_db_per_deg": slopes, **extra,
                 "db_percentiles": {"p": [0.5, 1, 5, 50, 95, 99, 99.5], "hh": _percentiles(hh, valid),
                                    "hv": _percentiles(hv, valid),
                                    "hvden": _percentiles(hvden, valid) if hvden is not None else [],
                                    "hvtex": _percentiles(hvtex, valid) if hvtex is not None else []}}
        (Path(out_root) / "stats").mkdir(parents=True, exist_ok=True)
        (Path(out_root) / "stats" / f"{scene}.json").write_text(json.dumps(stats))
        return scene, "ok", time.time() - start
    except Exception as error:  # one bad frame must not stop the batch
        traceback.print_exc()
        return scene, f"failed: {error}", time.time() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_root")
    parser.add_argument("frames", nargs="+", help="raw .zip / .SAFE paths, or one text file listing them")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--db-ranges", help="JSON file {arm: [lo, hi]} fixed in step 0")
    parser.add_argument("--repo", default=os.environ.get("ARKTALAS_VAE_REPO", str(Path.home() / "arktalas_vae")))
    args = parser.parse_args()
    frames = args.frames
    if len(frames) == 1 and frames[0].endswith(".txt"):
        frames = [line.strip() for line in Path(frames[0]).read_text().splitlines() if line.strip()]
    arms = tuple(a for a in args.arms.split(",") if a)
    unknown = set(arms) - set(ARMS) - set(OPTIONAL_ARMS)
    if unknown:
        raise SystemExit(f"unknown arms {sorted(unknown)}")
    db_range = dict(DB_RANGE)
    if args.db_ranges:
        db_range.update({k: tuple(v) for k, v in json.loads(Path(args.db_ranges).read_text()).items()})
    tasks = [(f, args.out_root, arms) for f in frames]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.repo, db_range),
                             max_tasks_per_child=20) as pool:
        for k, (scene, status, seconds) in enumerate(pool.map(process, tasks)):
            print(f"{k + 1}/{len(tasks)} {scene} {status} {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
