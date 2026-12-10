"""Physical Sentinel-1 frame product: encoding spec shared by the writer and the read-time recipes.

One GeoTIFF per frame (stage 2 of the raw-to-drift chain), physics only, no matcher recipe:

  band 1  HH sigma0, dB code (uint16)
  band 2  HV sigma0 after s1denoise thermal + texture-noise removal, dB code (uint16)
  band 3  incidence angle, code (uint16, 0.01 deg)
  band 4  mask (uint16): 0 sea, 2 land (MOD44W, undilated), 255 no data (HH sigma0 = 0: frame border)

Geometry: the 80 m GCP grid of the production preprocessing (Nansat 2x2 mean, resize(0.5), reprojected GCPs,
thin-plate spline), so a physical frame samples exactly like a production uint8 frame.
dB code: 0 = no value (sigma0 <= 0 or no data), else dB = code * DB_STEP + DB_OFFSET (0.01 dB steps from -80 dB).
Metadata: one JSON document in the GeoTIFF tag LIMOSAT_PHYSICAL (see ``SCHEMA``)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

SCHEMA = "limosat-s1-physical-v1"
TAG = "LIMOSAT_PHYSICAL"
DB_OFFSET, DB_STEP = -80.0, 0.01
IA_STEP = 0.01
BANDS = {"hh": 1, "hv": 2, "ia": 3, "mask": 4}
MASK_SEA, MASK_LAND, MASK_NODATA = 0, 2, 255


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


def encode_ia(degrees: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.nan_to_num(np.asarray(degrees, np.float64)) / IA_STEP), 0, 65535).astype(np.uint16)


def decode_ia(code: np.ndarray) -> np.ndarray:
    return np.asarray(code).astype(np.float32) * np.float32(IA_STEP)


# 8-bit alternative, tested against the 16-bit code (read-time requantisation; see notes M1).
U8_RANGES = {"hh": (-40.0, 0.0), "hv": (-50.0, -10.0)}


def requantise_u8(db: np.ndarray, band: str) -> np.ndarray:
    """What an 8-bit product (code 0 = no value, 1..255 over U8_RANGES[band]) would return for ``db``."""
    lo, hi = U8_RANGES[band]
    step = (hi - lo) / 254.0
    code = np.clip(np.rint((db - lo) / step), 0, 254) + 1
    return np.where(np.isfinite(db), lo + (code - 1) * step, np.nan).astype(np.float32)


@dataclass(frozen=True)
class PhysicalFrame:
    """Decoded physical product of one frame (80 m GCP grid)."""

    path: str
    hh_db: np.ndarray       # float32, NaN = no value
    hv_db: np.ndarray       # float32, NaN = no value
    ia_deg: np.ndarray      # float32
    mask: np.ndarray        # uint8: 0 sea, 2 land, 255 no data
    metadata: dict

    @property
    def data(self) -> np.ndarray:
        return self.mask != MASK_NODATA


def read_metadata(path: str | Path) -> dict:
    import rasterio
    with rasterio.open(path) as dataset:
        text = dataset.tags().get(TAG)
    if not text:
        raise ValueError(f"not a physical product (no {TAG} tag): {path}")
    document = json.loads(text)
    if document.get("schema") != SCHEMA:
        raise ValueError(f"unsupported physical product schema {document.get('schema')}: {path}")
    return document


@lru_cache(maxsize=8)
def read_frame(path: str, quantisation: str = "u16") -> PhysicalFrame:
    """Read and decode one physical product; ``quantisation='u8'`` simulates the 8-bit encoding."""
    import rasterio
    with rasterio.open(path) as dataset:
        hh, hv, ia, mask = dataset.read((1, 2, 3, 4))
        metadata = json.loads(dataset.tags()[TAG])
    hh_db, hv_db = decode_db(hh), decode_db(hv)
    if quantisation == "u8":
        hh_db, hv_db = requantise_u8(hh_db, "hh"), requantise_u8(hv_db, "hv")
    elif quantisation != "u16":
        raise ValueError(f"unknown quantisation {quantisation!r}")
    return PhysicalFrame(path, hh_db, hv_db, decode_ia(ia), mask.astype(np.uint8), metadata)
