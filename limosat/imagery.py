"""Rasterio-based sampling of north-up EPSG:3413 image tiles."""

from __future__ import annotations

import atexit
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import AffineTransformer, GCPTransformer
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from . import mosaic


@lru_cache(maxsize=4)
def read_scene(
    path: str | Path, invalid_from: int = 2
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read one grayscale image and its optional LiMOSAT invalid-pixel band.

    Pixels whose band-2 value is at least ``invalid_from`` are zeroed.
    """
    with rasterio.open(path) as dataset:
        image = dataset.read(1)
        mask = dataset.read(2).astype(np.uint8) if dataset.count >= 2 else None
    if image.dtype != np.uint8:
        finite = np.isfinite(image)
        if not finite.any():
            raise ValueError(f"image has no finite pixels: {path}")
        low, high = np.nanpercentile(image[finite], [1, 99])
        image = np.clip(
            (image - low) * 255.0 / max(float(high - low), 1.0e-9), 0, 255
        ).astype(np.uint8)
    else:
        image = image.copy()
    if mask is not None:
        image[mask >= invalid_from] = 0
    return image, mask


@dataclass
class _SceneTransform:
    width: int
    height: int
    transformer: AffineTransformer | GCPTransformer
    analysis_to_native: Transformer
    native_to_analysis: Transformer

    def analysis_to_pixels(
        self, x_m: np.ndarray, y_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        native_x, native_y = self.analysis_to_native.transform(x_m, y_m)
        rows, columns = self.transformer.rowcol(
            native_x, native_y, op=lambda value: value
        )
        return np.asarray(columns, dtype=np.float64), np.asarray(rows, dtype=np.float64)

    def pixels_to_analysis(
        self, columns: np.ndarray, rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        native_x, native_y = self.transformer.xy(rows, columns, offset="ul")
        x_m, y_m = self.native_to_analysis.transform(native_x, native_y)
        return np.asarray(x_m, dtype=np.float64), np.asarray(y_m, dtype=np.float64)


@lru_cache(maxsize=64)
def scene_transform(path: str | Path, analysis_epsg: int = 3413) -> _SceneTransform:
    """Return cached affine or thin-plate-spline pixel transforms."""
    if mosaic.is_mosaic(path):
        manifest = mosaic.load_manifest(str(path))
        return _SceneTransform(
            manifest.width,
            manifest.height,
            AffineTransformer(mosaic.affine(manifest)),
            Transformer.from_crs(analysis_epsg, manifest.epsg, always_xy=True),
            Transformer.from_crs(manifest.epsg, analysis_epsg, always_xy=True),
        )
    with rasterio.open(path) as dataset:
        gcps, gcp_crs = dataset.gcps
        if gcps:
            if gcp_crs is None:
                raise ValueError(f"ground-control points have no CRS: {path}")
            native_crs = gcp_crs
            pixel_transformer = GCPTransformer(gcps, tps=True)
        else:
            if dataset.crs is None:
                raise ValueError(f"image has neither CRS nor GCP CRS: {path}")
            native_crs = dataset.crs
            pixel_transformer = AffineTransformer(dataset.transform)
        return _SceneTransform(
            dataset.width,
            dataset.height,
            pixel_transformer,
            Transformer.from_crs(analysis_epsg, native_crs, always_xy=True),
            Transformer.from_crs(native_crs, analysis_epsg, always_xy=True),
        )


atexit.register(scene_transform.cache_clear)


@lru_cache(maxsize=2)
def _valid_integral(
    path: str, decimation: int, invalid_from: int = 2
) -> tuple[np.ndarray, int, int]:
    from rasterio.enums import Resampling

    with rasterio.open(path) as dataset:
        height, width = dataset.height // decimation, dataset.width // decimation
        if dataset.count >= 2:
            valid = dataset.read(
                2, out_shape=(height, width), resampling=Resampling.nearest
            ) < invalid_from
        else:
            valid = np.ones((height, width), dtype=bool)
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = valid.astype(np.int64).cumsum(0).cumsum(1)
    return integral, height, width


def valid_share_around(
    path: str | Path,
    x_m: np.ndarray,
    y_m: np.ndarray,
    window_m: float,
    pixel_size_m: float,
    analysis_epsg: int = 3413,
    decimation: int = 4,
    invalid_from: int = 2,
) -> np.ndarray:
    """Share of valid pixels in a square window (side ``window_m``) around points.

    Computed in raster geometry on a mask decimated by ``decimation``; pixels
    outside the raster count as invalid.
    """
    integral, height, width = _valid_integral(str(path), decimation, invalid_from)
    columns, rows = scene_transform(path, analysis_epsg).analysis_to_pixels(
        np.asarray(x_m, dtype=np.float64), np.asarray(y_m, dtype=np.float64)
    )
    half = max(1, int(round(window_m / 2.0 / (pixel_size_m * decimation))))
    finite = np.isfinite(columns) & np.isfinite(rows)
    c = np.where(finite, np.rint(columns / decimation), -1e9).astype(np.int64)
    r = np.where(finite, np.rint(rows / decimation), -1e9).astype(np.int64)
    c0, c1 = np.clip(c - half, 0, width), np.clip(c + half + 1, 0, width)
    r0, r1 = np.clip(r - half, 0, height), np.clip(r + half + 1, 0, height)
    total = integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]
    return total / float((2 * half + 1) ** 2)


class TargetPixelValidity:
    """Check composed EPSG:3413 endpoints against one target scene's mask."""

    def __init__(
        self, path: str | Path, analysis_epsg: int = 3413, invalid_from: int = 2
    ) -> None:
        self.transform = scene_transform(path, analysis_epsg)
        # Bit-packed along rows: a stitched pass is ~1e9 pixels, and up to 64 masks are cached.
        with rasterio.open(path) as dataset:
            self.mask = (
                np.packbits(dataset.read(2) < invalid_from, axis=1)
                if dataset.count >= 2 else None
            )

    def __call__(self, xy_m: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_m, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError("target positions must have shape (N, 2)")
        columns, rows = self.transform.analysis_to_pixels(xy[:, 0], xy[:, 1])
        inside = (
            np.isfinite(columns) & np.isfinite(rows)
            & (columns >= 0) & (columns <= self.transform.width - 1)
            & (rows >= 0) & (rows <= self.transform.height - 1)
        )
        if self.mask is not None and np.any(inside):
            indices = np.flatnonzero(inside)
            row = np.rint(rows[indices]).astype(np.int64)
            column = np.rint(columns[indices]).astype(np.int64)
            inside[indices] = (self.mask[row, column >> 3] >> (7 - (column & 7))) & 1
        return inside


@lru_cache(maxsize=64)
def _cached_target_validity(
    path: str, analysis_epsg: int, invalid_from: int
) -> TargetPixelValidity:
    """Frames are checked repeatedly as targets and as neighbours' siblings.

    Pan-Arctic passes interleave many frames, so eight entries missed most
    lookups; 64 masks of an EW scene (~5k x 5k) hold about 1.7 GB.
    """
    if mosaic.is_mosaic(path):
        return mosaic.MosaicValidity(path)
    return TargetPixelValidity(path, analysis_epsg, invalid_from)


class PhysicalFrameValidity(TargetPixelValidity):
    """Endpoint check on a physical frame product (limosat/physical.py): frame data where the mask is neither
    no-data nor border noise."""

    def __init__(self, path: str | Path, analysis_epsg: int = 3413) -> None:
        from . import physical
        self.transform = scene_transform(path, analysis_epsg)
        with rasterio.open(path) as dataset:
            mask = dataset.read(physical.BANDS["mask"])
            self.mask = np.packbits((mask != physical.MASK_NODATA) & (mask != physical.MASK_BORDER), axis=1)


@lru_cache(maxsize=64)
def _cached_target_validity_frame(path: str, analysis_epsg: int) -> PhysicalFrameValidity:
    return PhysicalFrameValidity(path, analysis_epsg)


# Sibling frames are read only near their catalogue footprint, which traces the
# raster border approximately; the exact check is always the raster itself.
_SIBLING_FOOTPRINT_BUFFER_M = 5_000.0


class PassPixelValidity:
    """Check endpoints against the target frame, then its same-pass frames.

    Frames cut from one acquisition pass are seconds apart, so a position that
    falls outside the target frame but on a valid pixel of an adjacent frame of
    the same pass was imaged at effectively the same time.
    """

    def __init__(
        self, image, siblings=(), analysis_epsg: int = 3413, invalid_from: int = 2
    ) -> None:
        self.target = _cached_target_validity(str(image.path), analysis_epsg, invalid_from)
        self.invalid_from = invalid_from
        self.siblings = tuple(siblings)
        self.analysis_epsg = analysis_epsg

    def __call__(self, xy_m: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy_m, dtype=np.float64)
        valid = np.array(self.target(xy), dtype=bool)
        for sibling in self.siblings:
            missing = np.flatnonzero(~valid & np.isfinite(xy).all(axis=1))
            if not len(missing):
                break
            if sibling.footprint is not None:
                near = shapely.contains_xy(
                    sibling.footprint.buffer(_SIBLING_FOOTPRINT_BUFFER_M),
                    xy[missing, 0], xy[missing, 1],
                )
                missing = missing[near]
                if not len(missing):
                    continue
            valid[missing] = _cached_target_validity(
                str(sibling.path), self.analysis_epsg, self.invalid_from
            )(xy[missing])
        return valid


def pass_pixel_validity_factory(images, analysis_epsg: int = 3413, invalid_from: int = 2):
    """Return ``image -> PassPixelValidity`` using catalogue acquisition passes."""
    passes: dict[tuple[str, int], list] = {}
    for image in images:
        if image.platform is not None and image.absolute_orbit is not None:
            passes.setdefault((image.platform, image.absolute_orbit), []).append(image)

    def factory(image) -> PassPixelValidity:
        siblings = [
            other
            for other in passes.get((image.platform, image.absolute_orbit), ())
            if other.image_id != image.image_id
        ]
        return PassPixelValidity(image, siblings, analysis_epsg, invalid_from)

    return factory


def projected_footprint(path: str | Path, analysis_epsg: int = 3413) -> BaseGeometry:
    """Trace an image border in the analysis CRS."""
    scene = scene_transform(path, analysis_epsg)
    x = _border_pixels(scene.width)
    y = _border_pixels(scene.height)
    columns = np.asarray(
        x + [scene.width] * len(y) + x[::-1] + [0] * len(y), dtype=np.float64
    )
    rows = np.asarray(
        [0] * len(x) + y + [scene.height] * len(x) + y[::-1], dtype=np.float64
    )
    projected_x, projected_y = scene.pixels_to_analysis(columns, rows)
    return Polygon(np.column_stack((projected_x, projected_y))).buffer(0)


def north_up_patch(
    path: str | Path,
    center_xy_m: tuple[float, float],
    pixels: int,
    pixel_size_m: float,
    analysis_epsg: int = 3413,
    transform_grid_spacing_px: int = 32,
    invalid_from: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample one projected north-up grayscale tile and validity mask."""
    if mosaic.is_mosaic(path):
        return mosaic.north_up_patch(path, center_xy_m, pixels, pixel_size_m, analysis_epsg)
    image, mask = read_scene(path, invalid_from)
    coarse_pixels = math.ceil((pixels - 1) / transform_grid_spacing_px) + 1
    offsets = np.linspace(
        -(pixels - 1) / 2.0 * pixel_size_m,
        (pixels - 1) / 2.0 * pixel_size_m,
        coarse_pixels,
        dtype=np.float64,
    )
    projected_x, y_offset = np.meshgrid(center_xy_m[0] + offsets, offsets)
    projected_y = center_xy_m[1] - y_offset
    columns, rows = scene_transform(path, analysis_epsg).analysis_to_pixels(
        projected_x.ravel(), projected_y.ravel()
    )
    sample_x = _interpolate_grid(columns.reshape(coarse_pixels, coarse_pixels), pixels)
    sample_y = _interpolate_grid(rows.reshape(coarse_pixels, coarse_pixels), pixels)
    finite = np.isfinite(sample_x) & np.isfinite(sample_y)
    # Remap from the source window the samples fall in (plus a margin): cv2.remap needs
    # sources under 32767 pixels a side (stitched passes are larger) and the result is the
    # same, since every interpolation neighbour of a sample lies inside the window.
    column0 = row0 = 0
    source_image, source_mask = image, mask
    if finite.any():
        column0 = int(np.clip(math.floor(sample_x[finite].min()) - 2, 0, image.shape[1]))
        row0 = int(np.clip(math.floor(sample_y[finite].min()) - 2, 0, image.shape[0]))
        column1 = int(np.clip(math.ceil(sample_x[finite].max()) + 3, column0, image.shape[1]))
        row1 = int(np.clip(math.ceil(sample_y[finite].max()) + 3, row0, image.shape[0]))
        source_image = image[row0:row1, column0:column1]
        source_mask = None if mask is None else mask[row0:row1, column0:column1]
    safe_x = np.where(finite, sample_x - column0, -1).astype(np.float32)
    safe_y = np.where(finite, sample_y - row0, -1).astype(np.float32)
    if source_image.size == 0:
        source_image = np.zeros((1, 1), image.dtype)
        source_mask = None if mask is None else np.full((1, 1), 255, mask.dtype)
        safe_x[:] = safe_y[:] = -2
    patch = cv2.remap(
        source_image,
        safe_x,
        safe_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    valid = (
        finite
        & (sample_x >= 0)
        & (sample_x <= image.shape[1] - 1)
        & (sample_y >= 0)
        & (sample_y <= image.shape[0] - 1)
    )
    if mask is not None:
        sampled_mask = cv2.remap(
            source_mask,
            safe_x,
            safe_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        valid &= sampled_mask < invalid_from
    patch = patch.astype(np.uint8, copy=False)
    patch[~valid] = 0
    return patch, valid


def projected_coordinates(
    points_px: np.ndarray,
    center_xy_m: tuple[float, float],
    pixels: int,
    pixel_size_m: float,
) -> np.ndarray:
    """Convert north-up tile pixels to float64 projected metre coordinates."""
    values = np.asarray(points_px, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("points_px must have shape (n, 2)")
    center_px = (pixels - 1) / 2.0
    return np.column_stack(
        (
            center_xy_m[0] + (values[:, 0] - center_px) * pixel_size_m,
            center_xy_m[1] - (values[:, 1] - center_px) * pixel_size_m,
        )
    ).astype(np.float64)


def _border_pixels(size: int, points: int = 10) -> list[int]:
    step = max(1, int(size / points))
    return list(range(0, size, step))[:points] + [size]


def _interpolate_grid(coarse: np.ndarray, pixels: int) -> np.ndarray:
    """Bilinearly expand a regular endpoint-aligned transform grid."""
    coordinate = np.arange(pixels, dtype=np.float64) * (
        (coarse.shape[0] - 1) / (pixels - 1)
    )
    lower = np.floor(coordinate).astype(np.int64)
    upper = np.minimum(lower + 1, coarse.shape[0] - 1)
    weight = coordinate - lower
    horizontal = (
        coarse[:, lower] * (1.0 - weight)[None, :]
        + coarse[:, upper] * weight[None, :]
    )
    full = (
        horizontal[lower] * (1.0 - weight)[:, None]
        + horizontal[upper] * weight[:, None]
    )
    return full.astype(np.float32)
