"""Physical Sentinel-1 frame product: encoding spec shared by the writer and the read-time recipes.

One GeoTIFF per frame (stage 2 of the raw-to-drift chain), physics only: no matcher recipe and no denoising choice.

v2 (current):
  band 1  HH sigma0, calibrated, no noise removal, dB code (uint16)
  band 2  HV sigma0, calibrated, no noise removal, dB code (uint16)
  band 3  incidence angle, code (uint16, 0.01 deg)
  band 4  mask (uint16): 0 sea, 1 border noise (IPF < 2.90 edge artefact), 2 land (MOD44W, undilated), 255 no data
  band 5  HV noise-equivalent sigma0 from the ESA annotation (range vectors, scalloping), dB code
  band 6  HV noise-equivalent sigma0 with the NERSC corrections (s1denoise NS/PB coefficients, Park et al. 2018),
          dB code; all 0 when no coefficients exist for the frame's platform / IPF
  band 7  HV noise-equivalent sigma0, NERSC total-gain / APG noise (s1denoise NERSC_TG, Korosov et al. 2022), dB
          code; all 0 when no APG coefficients exist (metadata hv_nesz.available says which bands hold data)
  Thermal and texture-noise removal happen at read time (``hv_denoised``), so the per-IPF denoising policy belongs to
  the versioned recipe, not to the stored product.
v1 (M1/M2 gate products): bands 1-4, HV already NERSC texture-denoised at 40 m, mask without the border class.

Geometry: an 80 m GCP grid (2x2 mean of the 40 m GRDM raster; annotation geolocation grid with GCP pixel/line halved,
reprojected to a local stereographic projection; read with a thin-plate spline).
dB code: 0 = no value (sigma0 <= 0 or no data), else dB = code * DB_STEP + DB_OFFSET (0.01 dB steps from -80 dB).
Metadata: one JSON document in the GeoTIFF tag LIMOSAT_PHYSICAL (see ``SCHEMA``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SCHEMA = "limosat-s1-physical-v2"
SCHEMAS = ("limosat-s1-physical-v1", SCHEMA)
TAG = "LIMOSAT_PHYSICAL"
DB_OFFSET, DB_STEP = -80.0, 0.01
IA_STEP = 0.01
BANDS = {"hh": 1, "hv": 2, "ia": 3, "mask": 4, "nesz_hv_esa": 5, "nesz_hv_nersc": 6, "nesz_hv_nersc_tg": 7}
NESZ_SOURCES = ("esa", "nersc", "nersc_tg")
MASK_SEA, MASK_BORDER, MASK_LAND, MASK_NODATA = 0, 1, 2, 255

# Read-time HV denoising. "thermal": sigma0 - NESZ. "texture": s1denoise remove_texture_noise (Park et al. 2019,
# Method 2: SNR-weighted mean of the thermal-corrected sigma0 and its Gaussian-smoothed version, plus the mean NESZ
# so the total power is kept), on the 80 m grid: the 40 m Gaussian (sigma 3 px = 120 m) becomes 1.5 px.
TEXTURE_SIGMA_PX, TEXTURE_WEIGHT = 1.5, 0.1
HV_METHODS = ("none",) + tuple(f"{s}_{m}" for s in NESZ_SOURCES for m in ("thermal", "texture"))


def nesz_source(method: str) -> str:
    """"nersc_tg_texture" -> "nersc_tg"."""
    return method.rsplit("_", 1)[0]


def nesz_available(metadata: dict) -> dict:
    """Which NESZ bands a v2 product holds (early v2 products only recorded nersc_available)."""
    hv_nesz = metadata.get("hv_nesz", {})
    return hv_nesz.get("available", {"esa": True, "nersc": bool(hv_nesz.get("nersc_available")), "nersc_tg": False})


def encode_db(linear: np.ndarray) -> np.ndarray:
    """Linear sigma0 -> uint16 dB code (0 where sigma0 <= 0 or not finite)."""
    x = np.asarray(linear, dtype=np.float64)
    ok = np.isfinite(x) & (x > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        code = np.rint((10.0 * np.log10(np.where(ok, x, 1.0)) - DB_OFFSET) / DB_STEP)
    return np.where(ok, np.clip(code, 1, 65535), 0).astype(np.uint16)


def decode_db(code: np.ndarray) -> np.ndarray:
    """uint16 dB code -> float32 dB, NaN for code 0."""
    c = np.asarray(code)
    return np.where(c > 0, c.astype(np.float32) * np.float32(DB_STEP) + np.float32(DB_OFFSET), np.nan).astype(np.float32)


def db_to_linear(db: np.ndarray) -> np.ndarray:
    return np.power(np.float32(10), np.asarray(db, np.float32) / np.float32(10)).astype(np.float32)


def encode_ia(degrees: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(np.asarray(degrees, np.float64)) / IA_STEP), 0, 65535).astype(np.uint16)


def decode_ia(code: np.ndarray) -> np.ndarray:
    return np.asarray(code).astype(np.float32) * np.float32(IA_STEP)


# 8-bit alternative, tested against the 16-bit code (read-time requantisation; see notes M1).
U8_RANGES = {"hh": (-50.0, 0.0), "hv": (-55.0, -5.0)}


def requantise_u8(db: np.ndarray, band: str) -> np.ndarray:
    """What an 8-bit product (code 0 = no value, 1..255 over U8_RANGES[band]) would return for ``db``."""
    lo, hi = U8_RANGES[band]
    step = (hi - lo) / 254.0
    code = np.clip(np.rint((db - lo) / step), 0, 254) + 1
    return np.where(np.isfinite(db), lo + (code - 1) * step, np.nan).astype(np.float32)


def _smooth_valid(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing normalised by the valid pixels, so no-data does not leak into the frame edge."""
    from scipy import ndimage as ndi
    w = ndi.gaussian_filter(valid.astype(np.float32), sigma)
    v = ndi.gaussian_filter(np.where(valid, x, 0).astype(np.float32), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 1e-3, v / w, np.nan).astype(np.float32)


def hv_denoised(hv_raw: np.ndarray, nesz: np.ndarray, method: str, valid: np.ndarray | None = None) -> np.ndarray:
    """HV linear sigma0 after read-time noise removal ("*_thermal" or "*_texture"; the prefix only says which NESZ the
    caller passes). Values <= 0 (below the noise floor) are returned as they are: the recipe decides what they become
    (fixmix: the HV range floor). NaN where there is no data."""
    raw = np.asarray(hv_raw, np.float32)
    n = np.asarray(nesz, np.float32)
    ok = np.isfinite(raw) & np.isfinite(n)
    if valid is not None:
        ok &= valid
    thermal = np.where(ok, raw - n, np.nan).astype(np.float32)
    if method.endswith("thermal"):
        return thermal
    if not method.endswith("texture"):
        raise ValueError(f"unknown HV denoising {method!r}")
    offset = np.float32(np.nanmean(n[ok])) if ok.any() else np.float32(0)
    g = _smooth_valid(thermal, ok, TEXTURE_SIGMA_PX)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = g / n
        out = (thermal * snr + np.float32(TEXTURE_WEIGHT) * g) / (snr + np.float32(TEXTURE_WEIGHT)) + offset
    return np.where(ok, out, np.nan).astype(np.float32)


def ipf_group(ipf: float, platform: str = "") -> str:
    """Processing-baseline groups with different border / noise handling (notes raw-to-drift, pre-conversion audit)."""
    if platform in ("S1C", "S1D"):
        return platform
    if ipf < 2.50:
        return "ipf<2.50"
    if ipf < 2.90:
        return "2.50<=ipf<2.90"
    if ipf < 3.40:
        return "2.90<=ipf<3.40"
    return "ipf>=3.40"


# HV denoising policy (read time; the writer also uses it to choose which variant to QC). From the IPF-group audit
# (notes raw-to-drift/ipf_audit): flattened HV banding medians 0.4-0.8 dB with the chosen NESZ in every group, against
# 1.7 (ESA, 2.50-2.90) and 4.4 dB (ESA/NERSC, < 2.50) otherwise. When the chosen NESZ is not offered (no coefficients,
# or implausible) the fallbacks are tried in order, then none: NERSC_TG first, as it beats ESA in 2.50-3.40
# (0.55-0.62 vs 0.68-1.7 dB) and was the only valid NESZ in 55 early-IPF-2.90 S1A frames of 13-15 Mar 2018.
HV_DENOISE = "nersc_texture"
HV_DENOISE_FALLBACK = ("nersc_tg_texture", "esa_texture")
HV_DENOISE_BY_GROUP = {"ipf<2.50": "nersc_tg_texture", "ipf>=3.40": "esa_texture", "S1C": "esa_texture",
                       "S1D": "esa_texture"}


def choose_hv_method(ipf: float, platform: str, available: dict, default: str = HV_DENOISE,
                     fallback=HV_DENOISE_FALLBACK, by_group: dict | None = None) -> str:
    """First HV denoising method of (group override or default, *fallback, none) whose NESZ the product offers."""
    by_group = HV_DENOISE_BY_GROUP if by_group is None else by_group
    method = by_group.get(ipf_group(ipf, platform), default)
    for candidate in [method] + ([fallback] if isinstance(fallback, str) else list(fallback)) + ["none"]:
        if candidate == "none" or available.get(nesz_source(candidate)):
            if candidate not in HV_METHODS:
                raise ValueError(f"unknown HV denoising {candidate!r}")
            return candidate
    return "none"


@dataclass(frozen=True)
class PhysicalFrame:
    """Decoded physical product of one frame (80 m GCP grid)."""

    path: str
    hh_db: np.ndarray       # float32, NaN = no value
    hv_db: np.ndarray       # float32, NaN = no value (v2: no noise removal; v1: NERSC texture-denoised at 40 m)
    ia_deg: np.ndarray      # float32
    mask: np.ndarray        # uint8: 0 sea, 1 border noise, 2 land, 255 no data
    metadata: dict
    nesz_db: dict | None = None   # v2: {"esa" | "nersc" | "nersc_tg": float32 dB or None when not available}

    @property
    def data(self) -> np.ndarray:
        return (self.mask != MASK_NODATA) & (self.mask != MASK_BORDER)

    @property
    def schema(self) -> str:
        return self.metadata.get("schema", "")


def read_metadata(path: str | Path) -> dict:
    import rasterio
    with rasterio.open(path) as dataset:
        text = dataset.tags().get(TAG)
    if not text:
        raise ValueError(f"not a physical product (no {TAG} tag): {path}")
    document = json.loads(text)
    if document.get("schema") not in SCHEMAS:
        raise ValueError(f"unsupported physical product schema {document.get('schema')}: {path}")
    return document


@lru_cache(maxsize=8)
def read_frame(path: str, quantisation: str = "u16") -> PhysicalFrame:
    """Read and decode one physical product; ``quantisation='u8'`` simulates the 8-bit encoding."""
    import rasterio
    with rasterio.open(path) as dataset:
        metadata = json.loads(dataset.tags()[TAG])
        if metadata.get("schema") not in SCHEMAS:
            raise ValueError(f"unsupported physical product schema {metadata.get('schema')}: {path}")
        hh, hv, ia, mask = dataset.read((1, 2, 3, 4))
        nesz = None
        if dataset.count >= 6:
            available = nesz_available(metadata)
            nesz = {}
            for source in NESZ_SOURCES:
                band = BANDS[f"nesz_hv_{source}"]
                nesz[source] = decode_db(dataset.read(band)) if available.get(source) and band <= dataset.count \
                    else None
    hh_db, hv_db = decode_db(hh), decode_db(hv)
    if quantisation == "u8":
        hh_db, hv_db = requantise_u8(hh_db, "hh"), requantise_u8(hv_db, "hv")
    elif quantisation != "u16":
        raise ValueError(f"unknown quantisation {quantisation!r}")
    return PhysicalFrame(path, hh_db, hv_db, decode_ia(ia), mask.astype(np.uint8), metadata, nesz)
