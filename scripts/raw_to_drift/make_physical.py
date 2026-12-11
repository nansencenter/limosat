"""Stage 2 of the raw-to-drift chain: one raw Sentinel-1 EW GRDM frame -> one physical product (limosat/physical.py, v2).

Physics only: no matcher recipe and no denoising choice. Nansat-free; all reading through ONE pinned s1denoise
checkout (S1D_SRC; its git commit is recorded and checked against --s1denoise-commit) plus GDAL:
  - HH, HV: calibrated sigma0 (DN^2 / sigmaNought LUT^2), no noise removal, 2x2 mean to 80 m;
  - HV NESZ: ESA annotation noise (range vectors, scalloping) and, where coefficients exist for the platform / IPF,
    the NERSC-corrected NESZ (s1denoise get_nesz_full_size), 2x2 mean. Read-time recipes subtract / texture-filter;
  - incidence angle: annotation geolocation grid (bicubic spline), sampled at the 80 m pixel origins;
  - GCPs: annotation geolocation grid, pixel corrected for GCP height (as Nansat fixgcp), pixel/line halved,
    reprojected to a local stereographic projection;
  - land: MOD44W (MOD44WPATH/MOD44W.vrt) warped onto the 80 m grid (thin-plate spline, nearest);
  - border noise, IPF < 2.90 only (2.90 on the IPF zeroes it): SNAP Remove-GRD-Border-Noise "Auto" (microwave-
    toolbox RemoveGRDBorderNoiseOp / BorderCutDetector): ESA MPC-0243 sect. 5.5 for 2.50 <= IPF < 2.90 (contiguous
    run from the range edge with sqrt(DN^2 - noise) < 0.5), Ali et al. 2018 bidirectional for IPF < 2.50; cuts
    regularised (median 51 lines, moving max 25, +5 px). Near and far range edges; not the first/last lines.
  - SAFE annotation, calibration, noise XMLs and manifest kept as <scene>.annotations.zip (calibration, NESZ and
    geolocation can be recomputed without the raw zip).
Also recorded (cheap, no correction applied): IA slopes of HH and of HV per read-time denoising method; HV
sub-swath banding per method; dB percentiles; AUX_CAL used; NERSC coefficient keys.

AUX_CAL files are pre-staged serially before the workers start (--prestage-only on a node with internet); workers
never download (parallel downloads raced, and compute nodes are offline).

Usage (preprocessing env, S1D_SRC on PYTHONPATH):
  python make_physical.py OUT_DIR FRAME [FRAME ...] [--workers N] [--prestage-only]
FRAME: raw .zip paths, or one .txt listing them. Output OUT_DIR/<scene>.tif, .json (metadata), .annotations.zip."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime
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
BANDING_MIN_BLOCKS = 8     # boundaries with fewer qualifying blocks are not scored
CREATION = ["TILED=YES", "BLOCKXSIZE=512", "BLOCKYSIZE=512", "COMPRESS=ZSTD", "ZSTD_LEVEL=9", "PREDICTOR=2",
            "NUM_THREADS=2", "BIGTIFF=IF_SAFER", "INTERLEAVE=BAND"]
# SNAP Remove-GRD-Border-Noise defaults (microwave-toolbox RemoveGRDBorderNoiseOp)
BORDER_LIMIT, TRIM_THRESHOLD = 2000, 0.5
MEDIAN_WINDOW, MAX_WINDOW, BUFFER = 51, 25, 5
RISE_FRACTION, VALID_EDGE_FRACTION, SCENE_SAMPLE_LINES, SCENE_SAMPLE_STEP = 0.5, 0.1, 8, 16
GCP_PIXEL_M = 40.0         # Nansat fixgcp pixel size for the GCP height correction
ANNOTATION_PARTS = ("/annotation/", "manifest.safe")


# ---------------------------------------------------------------- provenance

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
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- AUX_CAL

def aux_cal_name(frame: str) -> str:
    with zipfile.ZipFile(frame) as z:
        name = next(n for n in z.namelist() if n.endswith("manifest.safe"))
        text = z.read(name).decode("utf-8", "replace")
    for tag in re.findall(r"<[^>]*role=\"AUX_CAL\"[^>]*>", text):
        m = re.search(r"name=\"([^\"]+)\"", tag)
        if m:
            return m.group(1).split("/")[-1]
    raise RuntimeError(f"no AUX_CAL resource in the manifest of {frame}")


def prestage_aux(frames: list[str]) -> dict:
    """Download every AUX_CAL the frames need, one at a time (s1denoise's own download, run serially)."""
    from s1denoise import Sentinel1Image
    needed = {}
    for f in frames:
        needed.setdefault(aux_cal_name(f), f)
    for name, frame in sorted(needed.items()):
        Sentinel1Image(frame)          # downloads into $XDG_DATA_HOME/.s1denoise if missing
    return needed


def _offline_aux():
    """In workers: never download AUX_CAL (pre-staged); fail clearly if one is missing."""
    import s1denoise.sentinel1image as s1i
    if getattr(s1i, "_physical_offline", False):
        return
    original = s1i.Sentinel1ImageXml.download_aux_calibration

    def offline(self, filename):
        path = os.path.join(self.aux_data_dir, filename, "data", f"{self.platform.lower()}-aux-cal.xml")
        if not os.path.exists(path):
            raise RuntimeError(f"AUX_CAL {filename} not pre-staged in {self.aux_data_dir} (run --prestage-only)")
        return original(self, filename)

    s1i.Sentinel1ImageXml.download_aux_calibration = offline
    s1i._physical_offline = True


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


# ---------------------------------------------------------------- NERSC coefficients

def nersc_keys(image, scene: str) -> dict:
    """The coefficient keys s1denoise looks up for HV (same IPF adjustments as remove_texture_noise /
    import_denoisingCoefficients), and whether they exist. Missing keys make s1denoise silently use scaling 1."""
    platform, mode, resolution = scene.split("_")[:3]
    ipf = float(image.IPFversion)
    if ipf == 3.2:                                  # remove_texture_noise: 3.2 -> 3.1
        ipf = 3.1
    start = datetime.strptime(scene.split("_")[4], "%Y%m%dT%H%M%S")
    if platform == "S1B" and ipf == 2.72 and start >= datetime(2017, 1, 16, 13, 42, 34):
        ipf = 2.8
    params = image.load_denoising_parameters_json()
    base = f"{platform}_{mode}_{resolution}_HV"
    ns, pb = f"{base}_NS_{ipf:0.1f}", f"{base}_PB_{ipf:0.1f}"
    return {"ipf_used": ipf, "ns_key": ns, "pb_key": pb, "available": ns in params and pb in params}


# ---------------------------------------------------------------- arrays

def downsample_mean_2x2(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """preprocess._downsample_mean_2x2 (convolve, nearest edge, [::2, ::2]) cropped to the 80 m grid shape."""
    from scipy import ndimage as ndi
    kernel = np.full((2, 2), 0.25, dtype=np.float32)
    return ndi.convolve(arr.astype(np.float32), kernel, mode="nearest")[::2, ::2][: shape[0], : shape[1]]


def _db(linear):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (10.0 * np.log10(np.where(linear > 0, linear, np.nan))).astype(np.float32)


def fit_ia_slope(db: np.ndarray, ia: np.ndarray, valid: np.ndarray) -> float | None:
    """Exactly make_arms._fit_ia_slope (None when it cannot be fitted)."""
    ok = valid & np.isfinite(db) & np.isfinite(ia)
    d, a = db[ok][::7], ia[ok][::7]
    if d.size < 10_000:
        return None
    bins = np.floor(a).astype(int)
    centres, medians, counts = [], [], []
    for b in np.unique(bins):
        sel = bins == b
        if sel.sum() >= 500:
            centres.append(b + 0.5); medians.append(np.median(d[sel])); counts.append(sel.sum())
    if len(centres) < 5:
        return None
    return float(np.polyfit(centres, medians, 1, w=np.sqrt(counts))[0])


def subswath_boundaries(swath: np.ndarray) -> list[np.ndarray]:
    """Per boundary k|k+1, the first column of swath k+1 in each row (-1 where the row has no such boundary)."""
    out = []
    for k in range(1, int(swath.max())):
        right = swath == k + 1
        first = np.where(right.any(1), right.argmax(1), -1)
        first[~(swath == k).any(1)] = -1
        out.append(first)
    return out


def banding(db: np.ndarray, boundaries: list[np.ndarray], low_db: float | None) -> list[dict]:
    """Step (right - left median dB) across each sub-swath boundary, per azimuth block, median over blocks.

    Only blocks whose two strips hold >= 50 % values and (if low_db) whose joint median is below low_db count:
    there the noise floor dominates and a denoising error shows as a step."""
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
            if low_db is not None and np.nanmedian(np.concatenate([left.ravel(), right.ravel()])) > low_db:
                continue
            steps.append(np.nanmedian(right) - np.nanmedian(left))
        result.append({"boundary": f"{k + 1}|{k + 2}", "blocks": len(steps),
                       "step_db": float(np.median(steps)) if steps else None,
                       "step_iqr_db": float(np.subtract(*np.percentile(steps, [75, 25]))) if len(steps) > 3 else None})
    return result


def banding_summary(items: list[dict]) -> float | None:
    values = [abs(i["step_db"]) for i in items if i["step_db"] is not None and i["blocks"] >= BANDING_MIN_BLOCKS]
    return float(max(values)) if values else None


def _percentiles(db, valid):
    v = db[valid & np.isfinite(db)]
    if v.size == 0:
        return []
    v = v[:: max(1, v.size // 2_000_000)]
    return [float(x) for x in np.percentile(v, (0.5, 1, 5, 50, 95, 99, 99.5))]


# ---------------------------------------------------------------- border noise (SNAP RemoveGRDBorderNoiseOp)

def _noise_power_strip(noise_range: dict, rows: int, cols: np.ndarray) -> np.ndarray:
    """ESA range noise LUT (DN^2) at full-res columns ``cols`` for every line: linear in range within a vector,
    linear in line between vectors, clamped at the ends (SNAP noisePower / rangeValue)."""
    lines = np.asarray(noise_range["line"], float)
    per_vector = np.array([np.interp(cols, p, n) for p, n in zip(noise_range["pixel"], noise_range["noise"])])
    if len(lines) == 1:
        return np.broadcast_to(per_vector[0], (rows, cols.size)).copy()
    y = np.arange(rows, dtype=float)
    i = np.clip(np.searchsorted(lines, y, side="left") - 1, 0, len(lines) - 2)
    span = lines[i + 1] - lines[i]
    mu = np.clip(np.where(span > 0, (y - lines[i]) / np.where(span > 0, span, 1), 0), 0, 1)
    return (1 - mu)[:, None] * per_vector[i] + mu[:, None] * per_vector[i + 1]


def _esa_cut(amp: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Per line: number of contiguous edge samples with sqrt(max(a^2 - eta, 0)) < threshold or a NaN."""
    d = np.sqrt(np.maximum(amp * amp - noise, 0.0))
    border = (d < TRIM_THRESHOLD) | np.isnan(amp)
    border &= ~np.isnan(d) | np.isnan(amp)          # SNAP: NaN noise breaks the run
    stop = ~border
    return np.where(stop.any(1), stop.argmax(1), amp.shape[1])


def _jump_cut(amp: np.ndarray, scene_level: float) -> np.ndarray:
    """Ali et al. 2018 Alg. 3 with SNAP's relative thresholds, vectorised per line (deep border allowed)."""
    rows, depth = amp.shape
    out = np.zeros(rows, int)
    if depth < 12 or not scene_level > 0:
        return out
    a = np.nan_to_num(amp)
    edge_level = np.sort(np.where(np.isnan(amp[:, :10]), np.inf, amp[:, :10]), axis=1)   # NaN last
    valid_n = np.isfinite(edge_level).sum(1)
    upper_median = np.take_along_axis(edge_level, (valid_n // 2).clip(0, 9)[:, None], 1)[:, 0]
    edge_med = np.where(valid_n > 0, upper_median, 0.0)
    has_border = edge_med < VALID_EDGE_FRACTION * scene_level
    inner = np.where(np.isnan(amp[:, depth // 2:]), np.nan, amp[:, depth // 2:])
    interior = np.nanmedian(inner, axis=1)
    edge = np.maximum(edge_med, 1e-6 * scene_level)
    rise = np.maximum(2 * edge, np.minimum(RISE_FRACTION * np.nan_to_num(interior), 4 * edge))
    mean3 = (a[:, :-2] + a[:, 1:-1] + a[:, 2:]) / 3
    above = mean3 > rise[:, None]
    first = np.where(above.any(1), above.argmax(1) + 1, depth)
    return np.where(has_border, first, 0)


def _regularise(cuts: np.ndarray, drop_tiny: bool, depth: int) -> np.ndarray:
    from scipy import ndimage as ndi
    med = ndi.median_filter(cuts, size=MEDIAN_WINDOW, mode="nearest")
    mx = ndi.maximum_filter1d(med, size=MAX_WINDOW, mode="nearest")
    min_cut = 2 if drop_tiny else 1
    return np.minimum(np.where(mx < min_cut, 0, mx + 1 + BUFFER), depth)


def border_noise_mask(image, ipf: float, shape_full: tuple[int, int]) -> tuple[np.ndarray | None, dict]:
    """Full-resolution border-noise mask (near and far range) for IPF < 2.90, else None."""
    if ipf >= 2.90:
        return None, {"method": "none (IPF >= 2.90 zeroes no-value pixels)"}
    from osgeo import gdal
    rows, cols = shape_full
    ds = gdal.Open(image.measurements["HH"])
    method = "ESA MPC-0243" if ipf >= 2.50 else "bidirectional (Ali et al. 2018, SNAP relative thresholds)"
    depth = min(BORDER_LIMIT, cols // 2)
    scene_level = 0.0
    if ipf < 2.50:
        samples = []
        for k in range(SCENE_SAMPLE_LINES):
            y = int((k + 0.5) * rows / SCENE_SAMPLE_LINES)
            line = ds.ReadAsArray(0, y, cols, 1)[0, ::SCENE_SAMPLE_STEP].astype(float)
            samples.append(line[line > 0])
        s = np.concatenate(samples)
        scene_level = float(np.sort(s)[s.size // 2]) if s.size else 0.0
    mask = np.zeros(shape_full, bool)
    info = {"method": method, "depth_px_40m": depth}
    noise_range = image.noise_range("HH") if ipf >= 2.50 else None
    for side in ("near", "far"):
        c0 = 0 if side == "near" else cols - depth
        amp = ds.ReadAsArray(c0, 0, depth, rows).astype(float)
        cols_idx = np.arange(c0, c0 + depth)
        if side == "far":
            amp, cols_idx = amp[:, ::-1], cols_idx[::-1]
        if ipf >= 2.50:
            raw = _esa_cut(amp, _noise_power_strip(noise_range, rows, cols_idx.astype(float)))
            cut = _regularise(raw, drop_tiny=False, depth=depth)
        else:
            raw = _jump_cut(amp, scene_level)
            cut = _regularise(raw, drop_tiny=True, depth=depth)
        idx = np.arange(depth)[None, :] < cut[:, None]
        if side == "near":
            mask[:, :depth] |= idx
        else:
            mask[:, cols - depth:] |= idx[:, ::-1]
        info[f"{side}_px_40m"] = {"median": float(np.median(cut)), "p95": float(np.percentile(cut, 95)),
                                  "max": int(cut.max())}
    return mask, info


# ---------------------------------------------------------------- geometry and land

def gcps_80m(image):
    """Annotation geolocation grid -> GDAL GCPs on the 80 m grid, in a local stereographic projection."""
    from osgeo import gdal, osr
    g = image.geolocation("HH")
    line, pixel = np.meshgrid(g["line"], g["pixel"], indexing="ij")
    pixel = pixel + g["height"] / np.tan(np.radians(g["incidenceAngle"])) / GCP_PIXEL_M   # Nansat fixgcp
    lon, lat = np.asarray(g["longitude"], float), np.asarray(g["latitude"], float)
    lon_c = lon.copy()
    if np.ptp(lon_c) > 180:
        lon_c[lon_c < 0] += 360
    lat0, lon0 = float(np.median(lat)), float(np.median(lon_c))
    lon0 = lon0 - 360 if lon0 > 180 else lon0
    srs = osr.SpatialReference()
    srs.ImportFromProj4(f"+proj=stere +datum=WGS84 +ellps=WGS84 +lat_0={lat0:f} +lon_0={lon0:f} +no_defs")
    wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326)
    wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    tr = osr.CoordinateTransformation(wgs, srs)
    xyz = np.array(tr.TransformPoints(np.column_stack([lon.ravel(), lat.ravel()])))
    gcps = [gdal.GCP(float(x), float(y), 0.0, float(p) * 0.5, float(l) * 0.5)
            for (x, y, _), p, l in zip(xyz, pixel.ravel(), line.ravel())]
    return gcps, srs.ExportToWkt()


def land_mask(gcps, wkt: str, shape: tuple[int, int]) -> np.ndarray:
    """MOD44W warped onto the 80 m GCP grid (thin-plate spline, nearest): raw MOD44W values."""
    from osgeo import gdal
    rows, cols = shape
    dst = gdal.GetDriverByName("MEM").Create("", cols, rows, 1, gdal.GDT_Byte)
    dst.SetGCPs(gcps, wkt)
    src = gdal.Open(os.path.join(os.environ["MOD44WPATH"], "MOD44W.vrt"))
    gdal.Warp(dst, src, options=gdal.WarpOptions(resampleAlg="near", transformerOptions=["DST_METHOD=GCP_TPS"],
                                                 multithread=False))
    return dst.GetRasterBand(1).ReadAsArray()


def write_geotiff(path: Path, bands: list[np.ndarray], gcps, gcp_projection: str, metadata: dict):
    from osgeo import gdal
    rows, cols = bands[0].shape
    tmp = str(path) + ".tmp.tif"
    ds = gdal.GetDriverByName("GTiff").Create(tmp, cols, rows, len(bands), gdal.GDT_UInt16, options=CREATION)
    ds.SetGCPs(gcps, gcp_projection)
    ds.SetMetadataItem(phys.TAG, json.dumps(metadata))
    for k, array in enumerate(bands):
        ds.GetRasterBand(k + 1).WriteArray(array)
    for k, name in enumerate(metadata.get("band_names", [])):
        ds.GetRasterBand(k + 1).SetDescription(name)
    ds.FlushCache()
    ds = None
    os.replace(tmp, path)


def write_annotations(frame: str, out: Path) -> int:
    tmp = str(out) + ".tmp"
    with zipfile.ZipFile(frame) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as dst:
        for name in src.namelist():
            if any(part in name for part in ANNOTATION_PARTS) and not name.endswith("/"):
                dst.writestr(name, src.read(name))
    os.replace(tmp, out)
    return out.stat().st_size


# ---------------------------------------------------------------- one frame

def process(task):
    frame, out_dir, s1d_commit, *rest = task
    qc = rest[0] if rest else "policy"
    scene = Path(frame).name.removesuffix(".zip").removesuffix(".SAFE")
    out = Path(out_dir) / f"{scene}.tif"
    if out.exists() and out.with_suffix(".json").exists():
        return scene, "exists", 0.0
    t0 = time.time()
    steps = {}
    try:
        from scipy import ndimage as ndi
        from s1denoise import Sentinel1Image
        _offline_aux(); _safe_splines()
        t = time.time()
        image = Sentinel1Image(frame)
        ipf = float(image.IPFversion)
        platform = scene[:3]
        rows_f, cols_f = image.shape("HH")
        shape = (rows_f // 2, cols_f // 2)
        hh_full = np.nan_to_num(image.get_raw_sigma0_full_size("HH"), nan=0.0, copy=False)
        hh = downsample_mean_2x2(hh_full, shape); del hh_full
        hv_full = np.nan_to_num(image.get_raw_sigma0_full_size("HV"), nan=0.0, copy=False)
        hv = downsample_mean_2x2(hv_full, shape); del hv_full
        steps["calibrate_s"] = time.time() - t

        t = time.time()
        keys = nersc_keys(image, scene)
        tg_key = f"{scene[:16]}_APG_{float(image.IPFversion):04.2f}"       # s1denoise get_tg_scales_offsets
        tg_available = tg_key in image.load_denoising_parameters_json()
        nesz = {"esa": downsample_mean_2x2(image.get_nesz_full_size("HV", "ESA"), shape)}
        if keys["available"]:
            saved = image.IPFversion
            image.IPFversion = keys["ipf_used"] if saved == 3.2 else saved    # as remove_texture_noise
            nesz["nersc"] = downsample_mean_2x2(image.get_nesz_full_size("HV", "NERSC"), shape)
            image.IPFversion = saved
        if tg_available:
            nesz["nersc_tg"] = downsample_mean_2x2(image.get_nesz_full_size("HV", "NERSC_TG"), shape)
        steps["nesz_s"] = time.time() - t

        t = time.time()
        g = image.geolocation("HH")
        ia = image.geolocation_interpolator("HH", g["incidenceAngle"])(
            np.arange(0, rows_f, 2)[: shape[0]], np.arange(0, cols_f, 2)[: shape[1]]).astype(np.float32)
        gcps, wkt = gcps_80m(image)
        wm = land_mask(gcps, wkt, shape)
        border_full, border_info = border_noise_mask(image, ipf, (rows_f, cols_f))
        border = None
        if border_full is not None:
            border = border_full[: shape[0] * 2, : shape[1] * 2].reshape(shape[0], 2, shape[1], 2).any(axis=(1, 3))
        del border_full
        swath = image.subswathIndexMap("HV")[::2, ::2][: shape[0], : shape[1]]
        aux_cal = Path(image.xml.auxiliaryCalibration_file).parents[1].name
        steps["geometry_s"] = time.time() - t

        t = time.time()
        nodata = ~(hh > 0)
        # A NESZ is offered only if it is physically plausible: > -50 dB over 95 % of the data and >= -10 dB on at most
        # 0.1 % (EW HV NESZ is -35..-20 dB). Two failures seen, both silent in s1denoise:
        # - 8 July 2020 slices labelled IPF 2.82 inside IPF 3.31 datatakes: ~-91 dB (ESA) / negative (NERSC);
        # - 55 early-IPF-2.90 S1A frames of 13-15 Mar 2018: ESA/NERSC at -10..+12 dB over 1.3-12.6 % of the data.
        # Every other frame of winter 2017-18 (14,667) has no NESZ pixel >= -10 dB, so the split is clean.
        def plausible(n, d):
            v = n[d]
            ok = np.isfinite(v)
            return float(np.mean(ok & (v > 1e-5))), float(np.mean(ok & (v >= 0.1)))
        nesz_ok, nesz_high = {}, {}
        for s, n in nesz.items():
            nesz_ok[s], nesz_high[s] = plausible(n, ~nodata) if (~nodata).any() else (0.0, 0.0)
        nesz = {s: n for s, n in nesz.items() if nesz_ok[s] >= 0.95 and nesz_high[s] <= 0.001}
        mask = np.where(wm >= 2, phys.MASK_LAND, phys.MASK_SEA).astype(np.uint16)
        if border is not None:
            mask[border] = phys.MASK_BORDER
        mask[nodata] = phys.MASK_NODATA
        data = (mask != phys.MASK_NODATA) & (mask != phys.MASK_BORDER)
        hh_db, hv_raw_db = _db(hh), _db(hv)
        fit_valid = data & ~(ndi.maximum_filter(wm, size=LAND_DILATION_PX) >= 2)
        bounds = subswath_boundaries(swath)
        # QC (IA slope, banding, below-noise share) for raw HV and the method the read-time policy will use; "all"
        # (audits) does every method with a NESZ. A recipe choosing another method gets the fallback IA slope.
        policy_method = phys.choose_hv_method(ipf, platform, {s: True for s in nesz})
        qc_methods = [m for m in phys.HV_METHODS[1:] if phys.nesz_source(m) in nesz] if qc == "all" \
            else [m for m in (policy_method,) if m != "none"]
        hv_variants = {"none": hv_raw_db}
        for method in qc_methods:
            hv_variants[method] = _db(phys.hv_denoised(hv, nesz[phys.nesz_source(method)], method, valid=data))
        slopes = {"hh": fit_ia_slope(hh_db, ia, fit_valid),
                  "hv": {m: fit_ia_slope(v, ia, fit_valid) for m, v in hv_variants.items()}}
        band = {m: banding(v, bounds, BANDING_LOW_DB) for m, v in hv_variants.items()}
        # NESZ-shape check without the texture step's smoothing: raw - NESZ + mean(NESZ) keeps the total power and
        # stays positive, so the step across a sub-swath boundary measures the NESZ error itself.
        for source, n in nesz.items():
            if qc != "all" and source not in {phys.nesz_source(m) for m in qc_methods}:
                continue
            ok = data & np.isfinite(n)
            flat = np.where(ok, hv - n + np.float32(np.nanmean(n[ok])), np.nan)
            band[f"{source}_flattened"] = banding(_db(flat), bounds, BANDING_LOW_DB)
        band_hh = banding(hh_db, bounds, None)
        sea = data & (wm < 2)
        below = {m: float(np.mean(np.isnan(v[sea]))) if sea.any() else None for m, v in hv_variants.items()}
        steps["derive_s"] = time.time() - t

        t = time.time()
        s1d_path = Path(sys.modules["s1denoise"].__file__).resolve().parents[1]
        metadata = {
            "schema": phys.SCHEMA, "scene": scene, "sensor": "Sentinel-1 SAR", "platform": platform,
            "mode": "EW", "product": scene[4:16], "polarisations": ["HH", "HV"], "ipf_version": ipf,
            "ipf_group": phys.ipf_group(ipf, platform),
            "raw_input": {"name": Path(frame).name, "sha256": sha256(frame), "size_bytes": Path(frame).stat().st_size},
            "geometry": {"pixel_m": 80, "kind": "gcp_tps", "full_resolution_shape": [rows_f, cols_f],
                         "shape": list(shape), "gcps": len(gcps),
                         "gcp_source": "annotation geolocation grid, pixel += height / tan(IA) / 40 m, /2, "
                                       "local stereographic"},
            "encoding": {"db_offset": phys.DB_OFFSET, "db_step": phys.DB_STEP, "ia_step_deg": phys.IA_STEP,
                         "mask": {"sea": phys.MASK_SEA, "border_noise": phys.MASK_BORDER, "land": phys.MASK_LAND,
                                  "no_data": phys.MASK_NODATA},
                         "land_source": "MOD44W.vrt (MOD44WPATH), value >= 2 = land, TPS nearest",
                         "land_source_path": os.environ.get("MOD44WPATH", "")},
            "calibration": {"source": "s1denoise get_raw_sigma0_full_size (DN^2 / sigmaNought^2), 2x2 mean",
                            "aux_cal": aux_cal, "s1denoise_commit": s1d_commit, "s1denoise_path": str(s1d_path),
                            "spline_degree": "upstream (constant only for blocks too short to fit)"},
            "hh": {"noise_removal": "none"},
            "hv": {"noise_removal": "none (read time, see hv_nesz)"},
            "hv_nesz": {"esa": "s1denoise get_nesz_full_size('HV', 'ESA'), 2x2 mean",
                        "nersc": "s1denoise get_nesz_full_size('HV', 'NERSC'), 2x2 mean" if keys["available"]
                        else None,
                        "nersc_tg": "s1denoise get_nesz_full_size('HV', 'NERSC_TG'), 2x2 mean" if tg_available
                        else None,
                        "available": {s: s in nesz for s in phys.NESZ_SOURCES},
                        "plausible_share": nesz_ok, "above_minus10db_share": nesz_high,
                        "nersc_available": keys["available"], "nersc_keys": keys,
                        "nersc_tg_key": tg_key},
            "border_noise": {**border_info, "pixels_80m": int(border.sum()) if border is not None else 0},
            "hv_policy_method": policy_method, "qc_methods": ["none", *qc_methods],
            "ia_slope_db_per_deg": slopes,
            "ia_slope_fit": "median dB per 1-deg bin, sqrt(count)-weighted line, MOD44W land dilated 100 px excluded",
            "banding": {"hv": band, "hh": band_hh,
                        "hv_max_abs_step_db": {m: banding_summary(b) for m, b in band.items()},
                        "hh_max_abs_step_db": banding_summary(band_hh), "strip_px": BANDING_STRIP_PX,
                        "block_rows": BANDING_BLOCK_ROWS, "hv_low_db": BANDING_LOW_DB,
                        "min_blocks": BANDING_MIN_BLOCKS},
            "hv_below_noise_share_sea": below,
            "db_percentiles": {"p": [0.5, 1, 5, 50, 95, 99, 99.5], "hh": _percentiles(hh_db, data),
                               "hv": _percentiles(hv_raw_db, data)},
            "processing": {"code": "limosat scripts/raw_to_drift/make_physical.py", **code_version(),
                           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            "band_names": ["sigma0_HH_dB_code", "sigma0_HV_dB_code", "incidence_angle_code", "mask",
                           "nesz_HV_ESA_dB_code", "nesz_HV_NERSC_dB_code", "nesz_HV_NERSC_TG_dB_code"],
        }
        del hv_variants, hh_db, hv_raw_db, fit_valid, sea, data, nodata, swath, wm, image   # memory before encoding
        nesz_bands = [phys.encode_db(nesz[s]) if s in nesz else np.zeros(shape, np.uint16) for s in phys.NESZ_SOURCES]
        write_geotiff(out, [phys.encode_db(hh), phys.encode_db(hv), phys.encode_ia(ia), mask, *nesz_bands],
                      gcps, wkt, metadata)
        metadata["annotations_zip_bytes"] = write_annotations(frame, Path(out_dir) / f"{scene}.annotations.zip")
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
    p.add_argument("--qc", choices=("policy", "all"), default="policy",
                   help="QC raw HV + the policy's HV method (default) or every method with a NESZ (audits)")
    p.add_argument("--prestage-only", action="store_true", help="download the AUX_CAL files the frames need, then exit")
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
    staged = prestage_aux(frames)
    print(f"AUX_CAL staged: {len(staged)}", flush=True)
    if a.prestage_only:
        return
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    tasks = [(f, a.out_dir, commit, a.qc) for f in frames]
    # multiprocessing.Pool recycles workers safely; ProcessPoolExecutor(max_tasks_per_child) deadlocked on Python 3.11
    # when every worker reached its limit at once (seen at 160/282 = 16 workers x 10 tasks).
    import multiprocessing
    with multiprocessing.get_context("spawn").Pool(a.workers, maxtasksperchild=10) as pool:
        for k, (scene, status, seconds) in enumerate(pool.imap(process, tasks)):
            print(f"{k + 1}/{len(tasks)} {scene} {status} {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
