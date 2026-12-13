"""Stitch consecutive Sentinel-1 frames of one acquisition pass into one image.

Frames of the same platform and absolute orbit are resampled onto the analysis grid's pixel
lattice (pixel centres at ``(i + 0.5) * pixel_size_m`` in x and ``-(j + 0.5) * pixel_size_m``
in y) with the pipeline's own resampling (``imagery.north_up_patch``) and joined; where frames
overlap the earlier frame is kept. The pass image is a two-band GeoTIFF in the analysis CRS:
band 1 the grayscale image, band 2 the validity mask (0 valid, 255 invalid).

The pass catalogue lists each pass with its first frame's start as the image time and, for
every frame, its footprint and time, so each position keeps the time of the frame its pixels
came from (``ImageRecord.time_at``). Frame seams no longer cut the matching tiles.

``mosaic_catalogue`` does the same for physical frame products (limosat/physical.py) without writing pixels: each
pass becomes a virtual mosaic manifest (limosat/mosaic.py) that the matcher renders on demand.
"""

from __future__ import annotations

import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from .catalog import ImageRecord, load_catalogue
from . import mosaic
from .imagery import north_up_patch, projected_footprint

BLOCK_PX = 1024
_SCENE = re.compile(r"^(S1[A-D])_(EW_GRD._1S..)_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_")


def pass_groups(records: list[ImageRecord]) -> list[list[ImageRecord]]:
    """Frames grouped by platform and absolute orbit, each group in time order."""
    groups: dict[tuple[str, int], list[ImageRecord]] = {}
    for record in records:
        if record.platform is None or record.absolute_orbit is None:
            raise ValueError(f"{record.image_id}: platform and absolute orbit are needed to stitch passes")
        groups.setdefault((record.platform, record.absolute_orbit), []).append(record)
    return [sorted(group, key=lambda r: (r.time_utc, r.image_id)) for _key, group in sorted(groups.items())]


def pass_id(frames: list[ImageRecord]) -> str:
    """``<platform>_<product>_<first start>_<last stop>_<orbit>_<datatake>_PASS<frames>``."""
    first, last = _SCENE.match(frames[0].image_id), _SCENE.match(frames[-1].image_id)
    if first is None or last is None:
        raise ValueError(f"not a Sentinel-1 scene name: {frames[0].image_id} / {frames[-1].image_id}")
    return (f"{first.group(1)}_{first.group(2)}_{first.group(3)}_{last.group(4)}_"
            f"{first.group(5)}_{first.group(6)}_PASS{len(frames):02d}")


def stitch_pass(paths: list[str], destination: str | Path, *, pixel_size_m: float, analysis_epsg: int,
                transform_grid_spacing_px: int, invalid_from: int) -> tuple[list, float]:
    """Write the pass image; return the frame footprints and the valid share."""
    import rasterio
    from rasterio.transform import Affine

    footprints = [projected_footprint(path, analysis_epsg) for path in paths]
    minx, miny, maxx, maxy = unary_union(footprints).bounds
    size = pixel_size_m * BLOCK_PX
    block_col0, block_col1 = math.floor(minx / size), math.floor(maxx / size)
    block_row0, block_row1 = math.floor(-maxy / size), math.floor(-miny / size)
    height = (block_row1 - block_row0 + 1) * BLOCK_PX
    width = (block_col1 - block_col0 + 1) * BLOCK_PX
    image = np.zeros((height, width), np.uint8)
    valid = np.zeros((height, width), bool)
    for path, footprint in zip(paths, footprints):
        fx0, fy0, fx1, fy1 = footprint.bounds
        for block_row in range(math.floor(-fy1 / size), math.floor(-fy0 / size) + 1):
            for block_col in range(math.floor(fx0 / size), math.floor(fx1 / size) + 1):
                centre = ((block_col + 0.5) * size, -(block_row + 0.5) * size)
                patch, patch_valid = north_up_patch(path, centre, BLOCK_PX, pixel_size_m, analysis_epsg,
                                                    transform_grid_spacing_px, invalid_from)
                if not patch_valid.any():
                    continue
                row, col = (block_row - block_row0) * BLOCK_PX, (block_col - block_col0) * BLOCK_PX
                into_image = image[row:row + BLOCK_PX, col:col + BLOCK_PX]
                into_valid = valid[row:row + BLOCK_PX, col:col + BLOCK_PX]
                fill = patch_valid & ~into_valid  # earlier frames are kept
                into_image[fill] = patch[fill]
                into_valid[fill] = True
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    if not len(rows):
        raise ValueError(f"no valid pixels in the frames of {destination}")
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    image, valid = image[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    col0, row0 = block_col0 * BLOCK_PX + c0, block_row0 * BLOCK_PX + r0
    # Integer pixel coordinates fall on lattice pixel centres.
    transform = Affine(pixel_size_m, 0.0, (col0 + 0.5) * pixel_size_m, 0.0, -pixel_size_m,
                       -(row0 + 0.5) * pixel_size_m)
    temporary = f"{destination}.tmp"
    with rasterio.open(temporary, "w", driver="GTiff", width=image.shape[1], height=image.shape[0], count=2,
                       dtype="uint8", crs=f"EPSG:{analysis_epsg}", transform=transform, tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate", BIGTIFF="IF_SAFER") as dataset:
        dataset.write(image, 1)
        dataset.write(np.where(valid, 0, 255).astype(np.uint8), 2)
    os.replace(temporary, destination)
    return footprints, float(valid.mean())


def _stitch(arguments):
    paths, destination, options = arguments
    return stitch_pass(paths, destination, **options)


def stitch_catalogue(config, frame_catalogue: str | Path, output_directory: str | Path,
                     pass_catalogue: str | Path, workers: int = 1) -> dict:
    """Stitch every pass of a frame catalogue and write the pass catalogue (GeoJSON, analysis CRS)."""
    matcher = config.matcher
    options = dict(pixel_size_m=matcher.pixel_size_m, analysis_epsg=config.analysis_epsg,
                   transform_grid_spacing_px=matcher.transform_grid_spacing_px,
                   invalid_from=matcher.scene_mask_invalid_from)
    frames = load_catalogue(frame_catalogue, config.analysis_epsg).records
    missing = [str(record.path) for record in frames if not Path(record.path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} frame files missing, e.g. {missing[0]}")
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    groups = pass_groups(list(frames))
    jobs = [([str(r.path) for r in group], output_directory / f"{pass_id(group)}.tiff", options)
            for group in groups]
    features = []
    with ProcessPoolExecutor(max(1, workers)) as executor:
        for group, (_paths, destination, _options), (footprints, _share) in zip(
                groups, jobs, executor.map(_stitch, jobs)):
            features.append(_pass_feature(pass_id(group), destination, group, footprints))
    _write_pass_catalogue(features, config.analysis_epsg, pass_catalogue)
    return {"frames": len(frames), "passes": len(features), "pass_catalogue": str(pass_catalogue)}


def _write_pass_catalogue(features: list[dict], analysis_epsg: int, pass_catalogue: str | Path) -> None:
    features.sort(key=lambda feature: (feature["properties"]["datetime"], feature["id"]))
    document = {"type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": f"EPSG:{analysis_epsg}"}},
                "features": features}
    temporary = Path(f"{pass_catalogue}.tmp")
    temporary.write_text(json.dumps(document), encoding="utf-8")
    os.replace(temporary, pass_catalogue)


def _pass_feature(identifier: str, path: str | Path, group: list[ImageRecord], footprints: list) -> dict:
    return {
        "type": "Feature",
        "id": identifier,
        "geometry": mapping(unary_union(footprints).buffer(0)),
        "properties": {
            "image_id": identifier,
            "filepath": str(path),
            "datetime": group[0].time_utc.isoformat(),
            "platform": group[0].platform,
            "absolute_orbit": group[0].absolute_orbit,
            "frames": [{"scene_id": record.image_id, "time_utc": record.time_utc.isoformat(),
                        "footprint": mapping(footprint)}
                       for record, footprint in zip(group, footprints)],
        },
    }


def product_records(product_paths: list[str | Path]) -> list[ImageRecord]:
    """Frame records of physical products: id = scene name, time = sensing start (UTC)."""
    from datetime import datetime, timezone

    records = []
    for path in product_paths:
        name = Path(path).stem
        match = _SCENE.match(name)
        if match is None:
            raise ValueError(f"not a Sentinel-1 product name: {path}")
        start = datetime.strptime(match.group(3), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
        records.append(ImageRecord(name, Path(path), start, platform=match.group(1),
                                   absolute_orbit=int(match.group(5))))
    return records


def render_mosaic(manifest_path: str | Path, footprints: list, destination: str | Path) -> float:
    """Write a pass mosaic as a stored pass image (the ``stitch_pass`` format: band 1 the fixmix image, band 2 0
    valid / 255 invalid, analysis CRS, lattice-aligned). Only lattice blocks touching a frame footprint are rendered;
    the values are those the matcher would render at read time. Returns the valid share."""
    import rasterio
    from rasterio.windows import Window

    m = mosaic.load_manifest(str(manifest_path))
    size = mosaic.BLOCK_PX * m.pixel_m
    union = unary_union(footprints)
    blocks = []
    minx, miny, maxx, maxy = union.bounds
    for bj in range(math.floor(-maxy / size), math.floor(-miny / size) + 1):
        for bi in range(math.floor(minx / size), math.floor(maxx / size) + 1):
            if union.intersects(box(bi * size, -(bj + 1) * size, (bi + 1) * size, -bj * size)):
                blocks.append((bi, bj))
    bi0, bj0 = min(b[0] for b in blocks), min(b[1] for b in blocks)
    width = (max(b[0] for b in blocks) - bi0 + 1) * mosaic.BLOCK_PX
    height = (max(b[1] for b in blocks) - bj0 + 1) * mosaic.BLOCK_PX
    col0, row0 = bi0 * mosaic.BLOCK_PX, bj0 * mosaic.BLOCK_PX
    transform = rasterio.transform.Affine(m.pixel_m, 0.0, (col0 + 0.5) * m.pixel_m, 0.0, -m.pixel_m,
                                          -(row0 + 0.5) * m.pixel_m)
    temporary = f"{destination}.tmp"
    valid_pixels = 0
    with rasterio.open(temporary, "w", driver="GTiff", width=width, height=height, count=2, dtype="uint8",
                       crs=f"EPSG:{m.epsg}", transform=transform, tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate", BIGTIFF="IF_SAFER", nodata=None) as dataset:
        for row in range(0, height, 4096):                   # band 2 starts invalid everywhere
            rows = min(4096, height - row)
            dataset.write(np.full((rows, width), 255, np.uint8), 2, window=Window(0, row, width, rows))
        for bi, bj in blocks:
            image, valid = mosaic._block(m, bi, bj)
            window = Window((bi - bi0) * mosaic.BLOCK_PX, (bj - bj0) * mosaic.BLOCK_PX, mosaic.BLOCK_PX,
                            mosaic.BLOCK_PX)
            dataset.write(image, 1, window=window)
            dataset.write(np.where(valid, 0, 255).astype(np.uint8), 2, window=window)
            valid_pixels += int(valid.sum())
    mosaic._BLOCKS.clear()
    os.replace(temporary, destination)
    return valid_pixels / float(width * height)


def _render(arguments):
    return render_mosaic(*arguments)


def mosaic_catalogue(config, product_paths: list[str | Path], manifest_directory: str | Path,
                     pass_catalogue: str | Path, recipe: dict | None = None, render_workers: int = 0) -> dict:
    """One mosaic manifest per acquisition pass of physical products, and the pass catalogue (GeoJSON, analysis CRS).

    The manifest extent is the bounding box of the pass footprints on the global lattice of the matcher pixel size.
    Each frame is identified by the SHA256 of its metadata sidecar (``<product>.json``), which holds the raw input's
    SHA256 and every code and calibration version that made the product, so the manifest (whose SHA256 enters the
    pair fingerprint) changes whenever a product does, without hashing the rasters.

    ``render_workers`` > 0 also renders every mosaic once into a stored pass image beside its manifest and points the
    catalogue at the images: matching then reads stored images (as with stitched passes) instead of rendering
    blocks in every pair process."""
    import hashlib

    epsg, pixel_m = config.analysis_epsg, config.matcher.pixel_size_m
    records = product_records(product_paths)
    manifest_directory = Path(manifest_directory)
    manifest_directory.mkdir(parents=True, exist_ok=True)
    features = []
    for group in pass_groups(records):
        identifier = pass_id(group)
        footprints = [projected_footprint(record.path, epsg) for record in group]
        minx, miny, maxx, maxy = unary_union(footprints).bounds
        col0, col1 = math.floor(minx / pixel_m), math.ceil(maxx / pixel_m)
        row0, row1 = math.floor(-maxy / pixel_m), math.ceil(-miny / pixel_m)
        frames = [{"path": str(record.path), "start": record.time_utc.isoformat(),
                   "sidecar_sha256": hashlib.sha256(record.path.with_suffix(".json").read_bytes()).hexdigest()}
                  for record in group]
        path = manifest_directory / f"{identifier}{mosaic.SUFFIX}"
        mosaic.write_manifest(path, identifier, frames, recipe or {}, col0, row0, col1 - col0, row1 - row0,
                              pixel_m=pixel_m, epsg=epsg)
        features.append(_pass_feature(identifier, path, group, footprints))
    if render_workers:
        jobs = [(feature["properties"]["filepath"], [shape(f["footprint"]) for f in feature["properties"]["frames"]],
                 feature["properties"]["filepath"].replace(mosaic.SUFFIX, ".tiff")) for feature in features]
        with ProcessPoolExecutor(render_workers) as executor:
            for feature, job, _share in zip(features, jobs, executor.map(_render, jobs)):
                feature["properties"]["filepath"] = job[2]
    _write_pass_catalogue(features, epsg, pass_catalogue)
    return {"frames": len(records), "passes": len(features), "pass_catalogue": str(pass_catalogue)}
