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


RENDER_WINDOW_PX = 3840     # render windows: 6 x 6 matcher blocks; context margins cost ~18 % instead of ~130 %


def render_key(manifest_path: str | Path) -> str:
    """Identity of a rendered pass: SHA256 of the manifest without the product paths (pass id, frame identities and
    start times, recipe, lattice), so the same pass rendered from moved products, or by another run, is reused."""
    import hashlib

    document = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    document["frames"] = [{k: v for k, v in f.items() if k != "path"} for f in document["frames"]]
    return hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()


def render_mosaic(manifest_path: str | Path, footprints: list, destination: str | Path) -> float:
    """Write a pass mosaic as a stored pass image (the ``stitch_pass`` format: band 1 the fixmix image, band 2 0
    valid / 255 invalid, analysis CRS, lattice-aligned). Rendered in large lattice windows with every frame of the
    pass prepared (denoised, IA-corrected) once; windows away from the frame footprints are written invalid without
    rendering. The values are those the matcher would render at read time. Returns the valid share."""
    import rasterio
    from rasterio.windows import Window

    m = mosaic.load_manifest(str(manifest_path))
    union = unary_union(footprints)
    # image extent: the matcher blocks touching a footprint (as read-time rendering covers them)
    block = mosaic.BLOCK_PX
    minx, miny, maxx, maxy = union.bounds
    bstep = block * m.pixel_m
    col0, row0 = math.floor(minx / bstep) * block, math.floor(-maxy / bstep) * block
    width = (math.floor(maxx / bstep) + 1) * block - col0
    height = (math.floor(-miny / bstep) + 1) * block - row0
    size = RENDER_WINDOW_PX
    step = size * m.pixel_m
    transform = rasterio.transform.Affine(m.pixel_m, 0.0, (col0 + 0.5) * m.pixel_m, 0.0, -m.pixel_m,
                                          -(row0 + 0.5) * m.pixel_m)
    previous = mosaic._FRAME_CACHE_SIZE
    mosaic._FRAME_CACHE_SIZE = max(previous, len(m.frames))          # each frame prepared once per pass
    temporary = f"{destination}.{os.getpid()}.tmp"
    valid_pixels = 0
    try:
        with rasterio.open(temporary, "w", driver="GTiff", width=width, height=height, count=2, dtype="uint8",
                           crs=f"EPSG:{m.epsg}", transform=transform, tiled=True, blockxsize=512, blockysize=512,
                           compress="zstd", zstd_level=9, predictor=2, BIGTIFF="IF_SAFER") as dataset:
            for wj in range(math.floor(row0 / size), math.floor((row0 + height - 1) / size) + 1):
                for wi in range(math.floor(col0 / size), math.floor((col0 + width - 1) / size) + 1):
                    if union.intersects(box(wi * step, -(wj + 1) * step, (wi + 1) * step, -wj * step)):
                        image, valid = mosaic.render_lattice_window(m, wi * size, wj * size, size, size)
                    else:
                        image, valid = np.zeros((size, size), np.uint8), np.zeros((size, size), bool)
                    c0, r0 = max(wi * size, col0), max(wj * size, row0)          # the part inside the extent
                    c1, r1 = min((wi + 1) * size, col0 + width), min((wj + 1) * size, row0 + height)
                    cut = (slice(r0 - wj * size, r1 - wj * size), slice(c0 - wi * size, c1 - wi * size))
                    window = Window(c0 - col0, r0 - row0, c1 - c0, r1 - r0)
                    dataset.write(image[cut], 1, window=window)
                    dataset.write(np.where(valid[cut], 0, 255).astype(np.uint8), 2, window=window)
                    valid_pixels += int(valid[cut].sum())
        os.replace(temporary, destination)
    finally:
        mosaic._FRAME_CACHE_SIZE = previous
        mosaic._FRAMES.clear()
        if os.path.exists(temporary):
            os.remove(temporary)
    return valid_pixels / float(width * height)


def _render(arguments):
    return render_mosaic(*arguments)


def mosaic_catalogue(config, product_paths: list[str | Path], manifest_directory: str | Path,
                     pass_catalogue: str | Path, recipe: dict | None = None, render_workers: int = 0,
                     render_cache: str | Path | None = None) -> dict:
    """One mosaic manifest per acquisition pass of physical products, and the pass catalogue (GeoJSON, analysis CRS).

    The manifest extent is the bounding box of the pass footprints on the global lattice of the matcher pixel size.
    Each frame is identified by the SHA256 of its metadata sidecar (``<product>.json``), which holds the raw input's
    SHA256 and every code and calibration version that made the product, so the manifest (whose SHA256 enters the
    pair fingerprint) changes whenever a product does, without hashing the rasters.

    ``render_workers`` > 0 also renders every mosaic once into a stored pass image beside its manifest and points the
    catalogue at the images: matching then reads stored images (as with stitched passes) instead of rendering
    blocks in every pair process. With ``render_cache`` the images go to that directory as
    ``<pass id>-<render key>.tiff`` (``render_key``: products and recipe, not paths) and one already there is used
    as it is, so runs sharing passes render them once and share their pair products' image checksums."""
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
    rendered = 0
    if render_workers:
        jobs = []
        for feature in features:
            manifest = feature["properties"]["filepath"]
            if render_cache:
                Path(render_cache).mkdir(parents=True, exist_ok=True)
                image = Path(render_cache) / f"{feature['id']}-{render_key(manifest)[:16]}.tiff"
            else:
                image = Path(manifest.replace(mosaic.SUFFIX, ".tiff"))
            feature["properties"]["filepath"] = str(image)
            if not image.is_file():
                jobs.append((manifest, [shape(f["footprint"]) for f in feature["properties"]["frames"]], str(image)))
        with ProcessPoolExecutor(render_workers) as executor:
            rendered = sum(1 for _share in executor.map(_render, jobs))
    _write_pass_catalogue(features, epsg, pass_catalogue)
    return {"frames": len(records), "passes": len(features), "rendered": rendered,
            "pass_catalogue": str(pass_catalogue)}
