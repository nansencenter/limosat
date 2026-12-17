"""Read-time matcher images: a recipe applied to physical frame products over a virtual pass mosaic.

A catalogue image may point at a pass manifest (``*.mosaic.json``) instead of an image file. The manifest lists the
physical products (limosat/physical.py) of one acquisition pass, earliest frame first, a recipe, and the pass extent
on the global 80 m EPSG:3413 lattice. Nothing is stitched on disk: matcher tiles are rendered on demand.

Rendering is done in lattice blocks (``BLOCK_PX``), each with a context margin of one CLAHE tile, and every CLAHE tile
lies on the global lattice. A block therefore holds exactly the values a pass-wide rendering on that lattice would
hold, whichever patch asks for it, and blocks are cached. Patches are bilinear samples of the rendered blocks, the same
operation as sampling a stitched pass image.

The manifest's SHA256 is the image checksum of the pair fingerprint, and the manifest holds the recipe and the SHA256
of every physical product, so pair products from different recipes or product versions never share a fingerprint.

Recipe ``fixmix`` (preprocessing experiments, Dec 2026): per frame, HV noise removed with the per-IPF policy
(physical.HV_DENOISE*), HH and HV dB corrected to 35 deg incidence with the frame's fitted slopes, clipped to fixed
ranges (HV no value or below the noise floor = range floor); on the mosaic, a valid-normalised Gaussian (sigma 1 px),
scaling to 0..1, HV weight 0.5, uint8, CLAHE clip 2 on 160 px tiles."""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import physical

SCHEMA = "limosat-virtual-mosaic-v1"
SUFFIX = ".mosaic.json"
BLOCK_PX = 640

FIXMIX_DEFAULTS = {
    "name": "fixmix", "hh_range_db": [-33.0, -5.0], "hv_range_db": [-40.0, -16.0], "hv_weight": 0.5,
    "sigma_px": 1.0, "clahe_clip": 2.0, "clahe_tile_px": 160, "ia_reference_deg": 35.0,
    "ia_slope": "fitted", "hh_slope_fallback_db_per_deg": -0.22, "hv_slope_fallback_db_per_deg": 0.0,
    # Products store HV without noise removal; the recipe chooses it. hv_denoise_by_group: {physical.ipf_group(...):
    # method} overrides; hv_denoise_fallback: tried in order when the product does not offer the chosen NESZ, then
    # none. Defaults and their evidence: physical.HV_DENOISE*.
    "hv_denoise": physical.HV_DENOISE, "hv_denoise_fallback": list(physical.HV_DENOISE_FALLBACK),
    "hv_denoise_by_group": dict(physical.HV_DENOISE_BY_GROUP),
}


def hv_method(recipe: dict, metadata: dict) -> str:
    """The HV denoising a recipe applies to a frame with this metadata."""
    return physical.choose_hv_method(float(metadata.get("ipf_version", 0)), metadata.get("platform", ""),
                                     physical.nesz_available(metadata), recipe["hv_denoise"],
                                     recipe["hv_denoise_fallback"], recipe.get("hv_denoise_by_group", {}))


def frame_inputs(frame: physical.PhysicalFrame, recipe: dict) -> tuple[np.ndarray, np.ndarray, str]:
    """(HH dB, HV dB, HV method) before IA correction and clipping; HV <= noise floor becomes NaN (-> range floor)."""
    method = hv_method(recipe, frame.metadata)
    if method == "none":
        return frame.hh_db, frame.hv_db, method
    nesz = frame.nesz_db[physical.nesz_source(method)]
    linear = physical.hv_denoised(physical.db_to_linear(frame.hv_db), physical.db_to_linear(nesz), method,
                                  valid=frame.data)
    with np.errstate(divide="ignore", invalid="ignore"):
        hv_db = np.where(linear > 0, 10 * np.log10(linear), np.nan).astype(np.float32)
    return frame.hh_db, hv_db, method


def is_mosaic(path) -> bool:
    return str(path).endswith(SUFFIX)


@dataclass(frozen=True)
class Manifest:
    path: str
    pass_id: str
    frames: tuple[str, ...]
    recipe: dict
    pixel_m: float
    epsg: int
    col0: int
    row0: int
    width: int
    height: int
    clip_bounds_m: tuple[float, float, float, float] | None


@lru_cache(maxsize=256)
def load_manifest(path: str) -> Manifest:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"unsupported mosaic manifest {document.get('schema')}: {path}")
    lattice = document["lattice"]
    recipe = {**FIXMIX_DEFAULTS, **document["recipe"]}
    if recipe["name"] != "fixmix":
        raise ValueError(f"unknown recipe {recipe['name']!r}: {path}")
    bounds = document.get("clip_bounds_m")
    return Manifest(
        str(path), document["pass_id"], tuple(f["path"] for f in document["frames"]), recipe,
        float(lattice["pixel_m"]), int(lattice["epsg"]), int(lattice["col0"]), int(lattice["row0"]),
        int(lattice["width"]), int(lattice["height"]), tuple(bounds) if bounds else None,
    )


def write_manifest(path, pass_id, frames, recipe, col0, row0, width, height, clip_bounds_m=None,
                   pixel_m=80.0, epsg=3413, extra=None) -> dict:
    """``frames``: [{"path", "start", ...identity such as "sidecar_sha256"}], written earliest first."""
    document = {
        "schema": SCHEMA, "pass_id": pass_id,
        "frames": sorted(frames, key=lambda f: f["start"]),
        "recipe": {**FIXMIX_DEFAULTS, **recipe},
        "lattice": {"pixel_m": pixel_m, "epsg": epsg, "col0": col0, "row0": row0, "width": width, "height": height,
                    "convention": "pixel (c, r) centre at ((col0 + c + 0.5) px, -(row0 + r + 0.5) px)"},
        "clip_bounds_m": list(clip_bounds_m) if clip_bounds_m else None,
        **(extra or {}),
    }
    Path(path).write_text(json.dumps(document, indent=1), encoding="utf-8")
    return document


# ---------------------------------------------------------------- frames

@dataclass
class _Frame:
    hh: np.ndarray      # float32, IA-corrected, clipped HH dB (no value = range floor)
    hv: np.ndarray      # float32, IA-corrected, clipped HV dB
    data: np.ndarray    # uint8 1 = frame data (mask != no data)
    slopes: tuple[float, float]


_FRAMES: OrderedDict = OrderedDict()
# Cache sizes (values never depend on them). Coarse routing samples whole passes, so a run touches every block of
# its passes again and again: hold them. Defaults ~1.4 GB of frames and ~0.15 GB of blocks per process.
_FRAME_CACHE_SIZE = int(os.environ.get("LIMOSAT_MOSAIC_FRAMES", "6"))


def _recipe_key(recipe: dict) -> str:
    return json.dumps(recipe, sort_keys=True)


def _frame(path: str, recipe: dict) -> _Frame:
    key = (path, _recipe_key(recipe))
    if key in _FRAMES:
        _FRAMES.move_to_end(key)
        return _FRAMES[key]
    frame = physical.read_frame.__wrapped__(path)
    hh_db, hv_db, method = frame_inputs(frame, recipe)
    fitted = frame.metadata.get("ia_slope_db_per_deg", {})
    fitted = {"hh": fitted.get("hh"), "hv": fitted.get("hv", {}).get(method)}   # one HV slope per QC'd method

    def slope(name):
        value = fitted.get(name) if recipe["ia_slope"] == "fitted" else recipe["ia_slope"][name]
        if value is None or not np.isfinite(value):
            value = recipe[f"{name}_slope_fallback_db_per_deg"]
        return float(value)

    s_hh, s_hv = slope("hh"), slope("hv")
    da = frame.ia_deg - np.float32(recipe["ia_reference_deg"])
    (lo_h, hi_h), (lo_v, hi_v) = recipe["hh_range_db"], recipe["hv_range_db"]
    hh = np.clip(np.nan_to_num(hh_db - np.float32(s_hh) * da, nan=lo_h), lo_h, hi_h).astype(np.float32)
    hv = np.clip(np.nan_to_num(hv_db - np.float32(s_hv) * da, nan=lo_v), lo_v, hi_v).astype(np.float32)
    result = _Frame(hh, hv, frame.data.astype(np.uint8), (s_hh, s_hv))
    _FRAMES[key] = result
    while len(_FRAMES) > _FRAME_CACHE_SIZE:
        _FRAMES.popitem(last=False)
    return result


@lru_cache(maxsize=512)
def _frame_bounds(path: str, epsg: int) -> tuple[float, float, float, float]:
    from .imagery import projected_footprint
    return projected_footprint(path, epsg).bounds


# ---------------------------------------------------------------- rendering

GRID_PX = 32        # frame coordinates are exact on global lattice nodes every GRID_PX px, bilinear between


def _expand(coarse: np.ndarray, frac_rows: np.ndarray, frac_cols: np.ndarray) -> np.ndarray:
    """Bilinear values of a node grid at fractional node coordinates (separable)."""
    def weights(frac, n):
        lower = np.clip(np.floor(frac).astype(np.int64), 0, n - 2) if n > 1 else np.zeros(len(frac), np.int64)
        return lower, np.minimum(lower + 1, n - 1), frac - lower
    lc, uc, wc = weights(frac_cols, coarse.shape[1])
    lr, ur, wr = weights(frac_rows, coarse.shape[0])
    coarse = coarse.astype(np.float32)               # frame pixel coordinates < 1e5: float32 keeps < 0.01 px
    wc, wr = wc.astype(np.float32), wr.astype(np.float32)
    horizontal = coarse[:, lc] * (1 - wc)[None, :] + coarse[:, uc] * wc[None, :]
    return horizontal[lr] * (1 - wr)[:, None] + horizontal[ur] * wr[:, None]


def _frame_pixels(transform, col0: int, row0: int, width: int, height: int, pixel_m: float):
    """Frame (column, row) of every lattice pixel of a region, from exact transforms at global lattice nodes every
    GRID_PX px; the nodes do not depend on the region, so any window gives the same coordinates."""
    n_c0, n_r0 = (col0 // GRID_PX) * GRID_PX, (row0 // GRID_PX) * GRID_PX
    node_cols = np.arange(n_c0, col0 + width + GRID_PX, GRID_PX)
    node_rows = np.arange(n_r0, row0 + height + GRID_PX, GRID_PX)
    x, y = np.meshgrid((node_cols + 0.5) * pixel_m, -(node_rows + 0.5) * pixel_m)
    columns, rows = transform.analysis_to_pixels(x.ravel(), y.ravel())
    fc = (np.arange(col0, col0 + width) - n_c0) / GRID_PX
    fr = (np.arange(row0, row0 + height) - n_r0) / GRID_PX
    shape = (len(node_rows), len(node_cols))
    return _expand(columns.reshape(shape), fr, fc), _expand(rows.reshape(shape), fr, fc)


def _render_region(manifest: Manifest, col0: int, row0: int, width: int, height: int | None = None):
    """Mosaic the frames' recipe inputs on a lattice region: (hh, hv, valid), earliest frame first."""
    from .imagery import scene_transform
    height = width if height is None else height
    recipe = manifest.recipe
    lo_h, lo_v = recipe["hh_range_db"][0], recipe["hv_range_db"][0]
    hh = np.full((height, width), lo_h, np.float32)
    hv = np.full((height, width), lo_v, np.float32)
    valid = np.zeros((height, width), bool)
    px = manifest.pixel_m
    x0, x1 = (col0 + 0.5) * px, (col0 + width - 0.5) * px
    y1, y0 = -(row0 + 0.5) * px, -(row0 + height - 0.5) * px
    for path in manifest.frames:
        fx0, fy0, fx1, fy1 = _frame_bounds(path, manifest.epsg)
        if fx1 < x0 or fx0 > x1 or fy1 < y0 or fy0 > y1:
            continue
        # only the part of the region inside the frame's footprint bounds (+1 px) is resampled
        a0 = max(col0, math.floor(fx0 / px - 0.5) - 1); a1 = min(col0 + width, math.ceil(fx1 / px - 0.5) + 2)
        b0 = max(row0, math.floor(-fy1 / px - 0.5) - 1); b1 = min(row0 + height, math.ceil(-fy0 / px - 0.5) + 2)
        if a1 <= a0 or b1 <= b0:
            continue
        sub = (slice(b0 - row0, b1 - row0), slice(a0 - col0, a1 - col0))
        transform = scene_transform(path, manifest.epsg)
        sx, sy = _frame_pixels(transform, a0, b0, a1 - a0, b1 - b0, px)
        finite = np.isfinite(sx) & np.isfinite(sy)
        inside = finite & (sx >= 0) & (sx <= transform.width - 1) & (sy >= 0) & (sy <= transform.height - 1)
        if not inside.any():
            continue
        frame = _frame(path, recipe)
        c0 = int(max(0, math.floor(sx[inside].min()) - 2)); r0 = int(max(0, math.floor(sy[inside].min()) - 2))
        c1 = int(min(transform.width, math.ceil(sx[inside].max()) + 3))
        r1 = int(min(transform.height, math.ceil(sy[inside].max()) + 3))
        mx = np.where(finite, sx - c0, -1).astype(np.float32)
        my = np.where(finite, sy - r0, -1).astype(np.float32)
        data = cv2.remap(frame.data[r0:r1, c0:c1], mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=0).astype(bool) & inside
        fill = data & ~valid[sub]
        if not fill.any():
            continue
        for target, source in ((hh, frame.hh), (hv, frame.hv)):
            sampled = cv2.remap(source[r0:r1, c0:c1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            np.copyto(target[sub], sampled, where=fill)
        valid[sub] |= fill
    return hh, hv, valid


def fixmix(hh: np.ndarray, hv: np.ndarray, valid: np.ndarray, recipe: dict, crop: int = 0) -> np.ndarray:
    """fixmix uint8 of a lattice region (inputs already IA-corrected and clipped); CLAHE runs on the region minus
    ``crop`` pixels per side, whose size must be a whole number of CLAHE tiles."""
    (lo_h, hi_h), (lo_v, hi_v) = recipe["hh_range_db"], recipe["hv_range_db"]
    w = valid.astype(np.float32)
    sigma = recipe["sigma_px"]
    den = np.maximum(physical._gaussian(w, sigma), 1e-6)

    def smooth(x):
        return physical._gaussian(np.where(valid, x, 0.0), sigma) / den

    a = np.clip((smooth(hh) - lo_h) / (hi_h - lo_h), 0, 1)
    b = np.clip((smooth(hv) - lo_v) / (hi_v - lo_v), 0, 1)
    x = (1.0 - recipe["hv_weight"]) * a + recipe["hv_weight"] * b
    image = np.where(valid, np.clip(x * 255.0, 0, 255), 0).astype(np.uint8)
    if crop:
        image, valid = image[crop:-crop, crop:-crop], valid[crop:-crop, crop:-crop]
    tile = recipe["clahe_tile_px"]
    rows, cols = image.shape
    if rows % tile or cols % tile:
        raise ValueError(f"CLAHE region {image.shape} is not a whole number of {tile} px tiles")
    image = cv2.createCLAHE(clipLimit=recipe["clahe_clip"], tileGridSize=(cols // tile, rows // tile)).apply(image)
    return np.where(valid, image, 0).astype(np.uint8)


_BLOCKS: OrderedDict = OrderedDict()
_BLOCK_CACHE_SIZE = int(os.environ.get("LIMOSAT_MOSAIC_BLOCKS", "192"))
_GAUSS_MARGIN = 8


def render_lattice_window(manifest: Manifest, col0: int, row0: int, width: int, height: int):
    """uint8 image and validity of a lattice window whose origin and size are whole CLAHE tiles. Rendered with one
    CLAHE tile (+ the Gaussian's reach) of context on every side, so the values do not depend on the window: a whole
    pass rendered in large windows equals one rendered block by block."""
    tile = manifest.recipe["clahe_tile_px"]
    if col0 % tile or row0 % tile or width % tile or height % tile:
        raise ValueError("lattice windows must be whole CLAHE tiles")
    margin = tile + _GAUSS_MARGIN
    hh, hv, valid = _render_region(manifest, col0 - margin, row0 - margin, width + 2 * margin, height + 2 * margin)
    if valid.any():
        image = fixmix(hh, hv, valid, manifest.recipe, crop=_GAUSS_MARGIN)[tile:-tile, tile:-tile]
    else:
        image = np.zeros((height, width), np.uint8)
    valid = valid[margin:-margin, margin:-margin] & _extent_valid(manifest, col0, row0, width, height)
    return np.where(valid, image, 0).astype(np.uint8), valid


def _block(manifest: Manifest, bi: int, bj: int) -> tuple[np.ndarray, np.ndarray]:
    """Rendered uint8 image and validity of global lattice block (bi = column block, bj = row block)."""
    key = (manifest.path, bi, bj)
    if key in _BLOCKS:
        _BLOCKS.move_to_end(key)
        return _BLOCKS[key]
    result = render_lattice_window(manifest, bi * BLOCK_PX, bj * BLOCK_PX, BLOCK_PX, BLOCK_PX)
    _BLOCKS[key] = result
    while len(_BLOCKS) > _BLOCK_CACHE_SIZE:
        _BLOCKS.popitem(last=False)
    return result


def _extent_valid(manifest: Manifest, gcol0: int, grow0: int, width: int, height: int | None = None) -> np.ndarray:
    """Pixels of a lattice region inside the manifest extent and its clip bounds (pixel centres)."""
    cols = np.arange(gcol0, gcol0 + width)
    rows = np.arange(grow0, grow0 + (width if height is None else height))
    ok_c = (cols >= manifest.col0) & (cols < manifest.col0 + manifest.width)
    ok_r = (rows >= manifest.row0) & (rows < manifest.row0 + manifest.height)
    if manifest.clip_bounds_m is not None:
        xmin, ymin, xmax, ymax = manifest.clip_bounds_m
        x = (cols + 0.5) * manifest.pixel_m
        y = -(rows + 0.5) * manifest.pixel_m
        ok_c &= (x >= xmin) & (x <= xmax)
        ok_r &= (y >= ymin) & (y <= ymax)
    return ok_r[:, None] & ok_c[None, :]


def render_window(manifest: Manifest, gcol0: int, grow0: int, width: int, height: int):
    """uint8 image and validity of a global lattice window, assembled from cached blocks."""
    image = np.zeros((height, width), np.uint8)
    valid = np.zeros((height, width), bool)
    for bj in range(grow0 // BLOCK_PX, (grow0 + height - 1) // BLOCK_PX + 1):
        for bi in range(gcol0 // BLOCK_PX, (gcol0 + width - 1) // BLOCK_PX + 1):
            bimg, bval = _block(manifest, bi, bj)
            c0, r0 = max(gcol0, bi * BLOCK_PX), max(grow0, bj * BLOCK_PX)
            c1 = min(gcol0 + width, (bi + 1) * BLOCK_PX); r1 = min(grow0 + height, (bj + 1) * BLOCK_PX)
            image[r0 - grow0:r1 - grow0, c0 - gcol0:c1 - gcol0] = bimg[r0 - bj * BLOCK_PX:r1 - bj * BLOCK_PX,
                                                                       c0 - bi * BLOCK_PX:c1 - bi * BLOCK_PX]
            valid[r0 - grow0:r1 - grow0, c0 - gcol0:c1 - gcol0] = bval[r0 - bj * BLOCK_PX:r1 - bj * BLOCK_PX,
                                                                       c0 - bi * BLOCK_PX:c1 - bi * BLOCK_PX]
    return image, valid


def north_up_patch(path, center_xy_m, pixels: int, pixel_size_m: float, analysis_epsg: int = 3413):
    """Same contract as imagery.north_up_patch: bilinear image and nearest validity on a north-up tile."""
    manifest = load_manifest(str(path))
    if analysis_epsg != manifest.epsg:
        raise ValueError("mosaic lattice and requested tile differ in CRS")
    # Any tile pixel size is a bilinear point sample of the 80 m lattice image, as for a stored pass image
    # (coarse routing asks for coarser tiles).
    px = manifest.pixel_m
    offsets = (np.arange(pixels) - (pixels - 1) / 2.0) * pixel_size_m
    # lattice continuous coordinates: value of lattice pixel c sits at x = (c + 0.5) px
    gx = (center_xy_m[0] + offsets) / px - 0.5
    gy = -(center_xy_m[1] - offsets) / px - 0.5
    c0, c1 = math.floor(gx.min()) - 1, math.ceil(gx.max()) + 2
    r0, r1 = math.floor(gy.min()) - 1, math.ceil(gy.max()) + 2
    image, valid = render_window(manifest, c0, r0, c1 - c0, r1 - r0)
    mx, my = np.meshgrid((gx - c0).astype(np.float32), (gy - r0).astype(np.float32))
    patch = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ok = cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                   borderValue=0).astype(bool)
    patch = patch.astype(np.uint8, copy=False)
    patch[~ok] = 0
    return patch, ok


# ---------------------------------------------------------------- geometry and validity

def affine(manifest: Manifest):
    from rasterio.transform import Affine
    px = manifest.pixel_m
    return Affine(px, 0.0, (manifest.col0 + 0.5) * px, 0.0, -px, -(manifest.row0 + 0.5) * px)


class MosaicValidity:
    """Endpoint check on a mosaic: inside its extent and on frame data of any of its frames."""

    def __init__(self, path) -> None:
        self.manifest = load_manifest(str(path))

    def __call__(self, xy_m: np.ndarray) -> np.ndarray:
        from .imagery import _cached_target_validity_frame
        xy = np.asarray(xy_m, dtype=np.float64)
        m = self.manifest
        col = np.floor(xy[:, 0] / m.pixel_m).astype(np.int64)
        row = np.floor(-xy[:, 1] / m.pixel_m).astype(np.int64)
        ok = np.isfinite(xy).all(1) & (col >= m.col0) & (col < m.col0 + m.width) & (row >= m.row0) & \
            (row < m.row0 + m.height)
        if m.clip_bounds_m is not None:
            xmin, ymin, xmax, ymax = m.clip_bounds_m
            ok &= (xy[:, 0] >= xmin) & (xy[:, 0] <= xmax) & (xy[:, 1] >= ymin) & (xy[:, 1] <= ymax)
        found = np.zeros(len(xy), bool)
        for path in m.frames:
            todo = np.flatnonzero(ok & ~found)
            if not len(todo):
                break
            found[todo] = _cached_target_validity_frame(path, m.epsg)(xy[todo])
        return ok & found
