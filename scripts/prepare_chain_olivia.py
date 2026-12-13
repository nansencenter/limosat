#!/usr/bin/env python3
"""Prepare a chained pan-Arctic EfficientLoFTR run on Olivia (any UTC window).

Writes ``control/catalogue.json`` and ``control/config.json`` under the run root for
``submit_chain_olivia.sh``. The configuration is the production one: next-observation
planning on ice cells (land and AMSR2 ASI open water dropped) with backups for pairs
longer than 30 h and for cells within 10 km/day times the interval of the target's edge,
the OSI-SAF tile gate, land (OSM inland distance) plus ASI point
open-water exclusion, composition with the node fallback, shear point estimates and gap filling (code defaults), new points
seeded 3 km from existing trajectories (predicted occupancy: also those a sampled pair will
continue, at their interpolated position). Matching ignores the scenes'
band-2 land mask (land comes from the OSM raster). Primary pair products go to a shared
store keyed by matching fingerprint, so runs with the same matching settings reuse them.
"""

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

SOURCE_CATALOGUE_SHA256 = "12ba2654f82a7da78dff3724fd89f880583ea5347345009f2d7a57477c32f58d"
SIC_BASE_URL = "https://thredds.met.no/thredds/fileServer/osisaf/met.no/ice/conc"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.%d" % os.getpid())
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            if compact:
                json.dump(value, stream, separators=(",", ":"))
            else:
                json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def utc_day(value):
    return datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def parse_utc(value):
    value = str(value).strip().replace(" ", "T", 1)
    for suffix in ("Z", "+00:00", "+0000"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    else:
        raise ValueError("timestamp is not explicitly UTC: %s" % value)
    fmt = "%Y-%m-%dT%H:%M:%S.%f" if "." in value else "%Y-%m-%dT%H:%M:%S"
    return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)


def feature_timestamp(properties):
    for name in ("datetime", "timestamp", "time_utc", "start_datetime"):
        value = properties.get(name)
        if value:
            return parse_utc(value)
    return None


def feature_filename(feature, properties):
    value = properties.get("filename") or properties.get("filepath") or properties.get("path")
    if value:
        return Path(str(value)).name
    for asset in (feature.get("assets") or {}).values():
        if asset.get("href"):
            return Path(str(asset["href"])).name
    return None


def prepare_catalogue(source_catalogue, scene_root, destination, start_utc, stop_utc,
                      expected_source_sha256=SOURCE_CATALOGUE_SHA256, expected_images=None):
    """Select the window's scenes from the STAC catalogue and point them at ``scene_root``."""
    actual_source_sha256 = file_sha256(source_catalogue)
    if expected_source_sha256 and actual_source_sha256 != expected_source_sha256:
        raise ValueError(
            "source catalogue SHA256 mismatch: expected %s, found %s"
            % (expected_source_sha256, actual_source_sha256)
        )
    with Path(source_catalogue).open(encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict) or not isinstance(document.get("features"), list):
        raise ValueError("source catalogue is not a GeoJSON/STAC FeatureCollection")
    selected, missing, image_ids = [], [], []
    for original in document["features"]:
        feature = dict(original)
        properties = dict(feature.get("properties") or {})
        timestamp = feature_timestamp(properties)
        if timestamp is None or not start_utc <= timestamp < stop_utc:
            continue
        filename = feature_filename(feature, properties)
        if not filename:
            raise ValueError("selected feature has no raster filename")
        image_id = str(properties.get("scene_id") or feature.get("id") or Path(filename).stem)
        raster = Path(scene_root) / ("%04d" % timestamp.year) / ("%02d" % timestamp.month) / filename
        properties["scene_id"] = image_id
        properties["filepath"] = str(raster)
        feature["properties"] = properties
        selected.append(feature)
        image_ids.append(image_id)
        if not raster.is_file():
            missing.append(str(raster))
    if expected_images is not None and len(selected) != expected_images:
        raise ValueError("expected %d catalogue images, found %d" % (expected_images, len(selected)))
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("selected catalogue image IDs are not globally unique")
    if missing:
        raise FileNotFoundError("%d raster paths are missing; first: %s" % (len(missing), missing[0]))
    write_json_atomic(destination, dict(document, features=selected), compact=True)
    return {
        "catalogue_images": len(selected),
        "catalogue_sha256": file_sha256(destination),
        "source_catalogue_sha256": actual_source_sha256,
    }


def prepare_products(products_root, destination, start_utc, stop_utc, expected_images=None):
    """List the physical frame products (limosat/physical.py) whose sensing starts in the window, one path per line;
    the chain's first stage turns them into pass mosaics (limosat mosaic-passes)."""
    selected = []
    month = datetime(start_utc.year, start_utc.month, 1, tzinfo=timezone.utc)
    while month < stop_utc:
        for path in sorted((Path(products_root) / ("%04d" % month.year) / ("%02d" % month.month)).glob("S1*.tif")):
            start = datetime.strptime(path.name[17:32], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
            if start_utc <= start < stop_utc:
                if not path.with_suffix(".json").is_file():
                    raise FileNotFoundError("product without its metadata sidecar: %s" % path)
                selected.append(str(path))
        month = (month + timedelta(days=32)).replace(day=1)
    if not selected:
        raise ValueError("no physical products in the window under %s" % products_root)
    if expected_images is not None and len(selected) != expected_images:
        raise ValueError("expected %d products, found %d" % (expected_images, len(selected)))
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(selected) + "\n", encoding="utf-8")
    return {"catalogue_images": len(selected), "products_sha256": file_sha256(path)}


def sic_filename(day):
    return "ice_conc_nh_polstere-100_multi_%s1200.nc" % day


def sic_days(start_utc, stop_utc):
    """OSI-SAF days covering the window with the gate's one-day tolerance."""
    day = (start_utc - timedelta(days=1)).date()
    while day <= stop_utc.date():
        yield day.strftime("%Y%m%d")
        day += timedelta(days=1)


def prepare_sic(root, days, download=False, base_url=SIC_BASE_URL):
    """Check (or download) the OSI-SAF daily files and write their SHA256SUMS."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for day in days:
        destination = root / sic_filename(day)
        if destination.is_file() and destination.stat().st_size:
            continue
        if not download:
            raise FileNotFoundError("missing %s; rerun with --download-sic" % destination)
        temporary = destination.with_name(destination.name + ".part")
        url = "%s/%s/%s/%s" % (base_url.rstrip("/"), day[:4], day[4:6], destination.name)
        try:
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--output", str(temporary), url],
                check=True,
            )
            os.replace(str(temporary), str(destination))
        finally:
            if temporary.exists():
                temporary.unlink()
    checksums = {sic_filename(day): file_sha256(root / sic_filename(day)) for day in days}
    (root / "SHA256SUMS").write_text(
        "".join("%s  %s\n" % (checksum, name) for name, checksum in sorted(checksums.items())),
        encoding="utf-8",
    )
    return checksums


def asi_coverage(root, grid, start_utc, stop_utc):
    """Count available daily ASI files (prepare replaces a missing day by the nearest day within three,
    and stops beyond that)."""
    present, missing = 0, []
    day = start_utc.date()
    while day < stop_utc.date():
        name = "asi-AMSR2-%s-%s-v5.4" % (grid, day.strftime("%Y%m%d"))
        year = Path(root) / day.strftime("%Y")
        if (year / day.strftime("%b").lower() / (name + ".tif")).is_file() or (year / (name + ".nc")).is_file():
            present += 1
        else:
            missing.append(day.isoformat())
        day += timedelta(days=1)
    return {"present_days": present, "missing_days": missing}


def run_config(arguments, catalogue, run_root):
    """The run configuration: paths, the inputs Olivia provides, and the choices this script
    exposes. Every method setting not written here is the code's default (limosat/config.py),
    which is the current best method."""
    surface = {
        "land_raster": str(arguments.land_raster),
        "point_sic_root": str(arguments.asi_root),
        "point_sic_grid": arguments.asi_grid,
    }
    if arguments.asi_fallback_root:
        surface["point_sic_fallback_root"] = str(arguments.asi_fallback_root)
        surface["point_sic_fallback_grid"] = arguments.asi_fallback_grid
    config = {
        "run_id": arguments.run_id,
        "catalogue": str(catalogue),
        "database": str(run_root / "outputs" / "limosat.sqlite"),
        "output_directory": str(run_root / "outputs"),
        "pair_product_directory": str(run_root / "work" / "pair-products"),
        # Written by the prepare stage; pair products record and check scene checksums.
        "scene_checksums": str(run_root / "control" / "scene-checksums.json"),
        "matcher": {
            "repository": str(arguments.official_repository),
            "checkpoint": str(arguments.checkpoint),
            "device": "cuda",
            "maximum_speed_m_per_day": arguments.maximum_speed_m_per_day,
            "scene_mask_invalid_from": arguments.scene_mask_invalid_from,
        },
        "routing": {
            "require_orbit_metadata": True,
            "next_observation_backup_after_hours": arguments.backup_after_hours,
            "next_observation_edge_drift_m_per_day": arguments.edge_drift_m_per_day or None,
            "plan_surface_cells": True,
        },
        "open_water": {"enabled": True, "sic_root": str(arguments.sic_root)},
        "surface": surface,
        "trajectories": {
            "new_point_exclusion_radius_m": arguments.new_point_exclusion_radius_m,
        },
    }
    if not arguments.no_pair_store:
        config["pair_store_directory"] = str(arguments.pair_store)
    return config


def parser():
    project_id = os.environ.get("PROJECT_ID", "nn9878k")
    user = os.environ.get("USER", "seachu")
    project_root = Path("/cluster/projects") / project_id / user
    work_root = Path("/cluster/work/projects") / project_id / user
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-id", required=True)
    result.add_argument("--run-root", type=Path, required=True)
    result.add_argument("--start", type=utc_day, required=True, help="first UTC day (YYYY-MM-DD)")
    result.add_argument("--stop", type=utc_day, required=True, help="UTC day after the window")
    result.add_argument(
        "--source-catalogue",
        type=Path,
        default=project_root / "arktalas-deployment" / "data"
        / "201905_202007_image_catalog_nirdsync_20260824T220354Z.json",
    )
    result.add_argument("--expected-source-sha256", default=SOURCE_CATALOGUE_SHA256)
    result.add_argument(
        "--scene-root", type=Path,
        default=work_root / "limosat_staging" / "201905_202007" / "s1_preprocessed",
    )
    result.add_argument("--official-repository", type=Path, default=project_root / "EfficientLoFTR")
    result.add_argument(
        "--checkpoint", type=Path,
        default=project_root / "checkpoints" / "efficientloftr" / "eloftr_outdoor.ckpt",
    )
    result.add_argument("--sic-root", type=Path, required=True, help="OSI-SAF daily NetCDF directory")
    result.add_argument("--download-sic", action="store_true")
    result.add_argument("--land-raster", type=Path, required=True)
    result.add_argument("--asi-root", type=Path, required=True)
    result.add_argument("--asi-grid", default="n3125")
    result.add_argument("--asi-fallback-root", type=Path)
    result.add_argument("--asi-fallback-grid", default="n6250")
    result.add_argument("--expected-images", type=int, help="fail unless the window has this many scenes")
    result.add_argument("--maximum-speed-m-per-day", type=float, default=43200.0)
    result.add_argument(
        "--scene-mask-invalid-from", type=int, choices=(2, 3), default=3,
        help="2 keeps the scenes' band-2 land mask, which has false land near the date line",
    )
    result.add_argument("--backup-after-hours", type=float, default=30.0,
                        help="next-observation pairs longer than this get a backup pair")
    result.add_argument("--edge-drift-m-per-day", type=float, default=10000.0,
                        help="cells this drift speed times the interval from the target's edge get a "
                        "backup pair (0: off)")
    result.add_argument("--new-point-exclusion-radius-m", type=float, default=3000.0)
    result.add_argument(
        "--pair-store", type=Path, default=work_root / "eloftr-pair-store",
        help="shared primary pair-product store (keyed by matching fingerprint); "
        "archived to NIRD with scripts/sync_pair_store_nird.sh",
    )
    result.add_argument("--physical-products", type=Path,
                        help="physical frame products (<root>/YYYY/MM/*.tif) instead of the preprocessed scenes: the "
                        "chain starts by writing one virtual mosaic per acquisition pass (limosat mosaic-passes)")
    result.add_argument("--frames", action="store_true",
                        help="match the catalogue's frames as they are instead of stitched acquisition passes")
    result.add_argument("--no-pair-store", action="store_true",
                        help="keep primary pair products inside the run")
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    run_root = arguments.run_root
    if (run_root / "control" / "config.json").exists():
        raise SystemExit("run already prepared: %s" % (run_root / "control" / "config.json"))
    if arguments.physical_products and arguments.frames:
        raise SystemExit("--physical-products always matches pass mosaics; drop --frames")
    images = ((arguments.physical_products,) if arguments.physical_products
              else (arguments.source_catalogue, arguments.scene_root))
    for required in (
        *images, arguments.official_repository,
        arguments.checkpoint, arguments.land_raster, arguments.asi_root,
    ):
        if not required.exists():
            raise SystemExit("missing required input: %s" % required)
    for directory in ("control", "logs", "outputs", "work"):
        (run_root / directory).mkdir(parents=True, exist_ok=True)

    sic_checksums = prepare_sic(
        arguments.sic_root, tuple(sic_days(arguments.start, arguments.stop)),
        download=arguments.download_sic,
    )
    # Frames are stitched into acquisition passes by the chain's first stage (limosat
    # stitch-passes), which writes the pass catalogue the run uses; --frames runs on frames.
    # Physical products become pass mosaics in the same stage (limosat mosaic-passes).
    catalogue = run_root / "control" / "catalogue.json"
    if arguments.physical_products:
        catalogue_summary = prepare_products(
            arguments.physical_products, run_root / "control" / "products.txt",
            arguments.start, arguments.stop, expected_images=arguments.expected_images,
        )
    else:
        frames = catalogue if arguments.frames else run_root / "control" / "frames.json"
        catalogue_summary = prepare_catalogue(
            arguments.source_catalogue, arguments.scene_root, frames,
            arguments.start, arguments.stop,
            expected_source_sha256=arguments.expected_source_sha256,
            expected_images=arguments.expected_images,
        )
    config_path = run_root / "control" / "config.json"
    write_json_atomic(config_path, run_config(arguments, catalogue, run_root))
    report = {
        "schema_version": "chain-olivia-preparation-v1",
        "run_id": arguments.run_id,
        "run_root": str(run_root),
        "window_utc": [arguments.start.isoformat(), arguments.stop.isoformat()],
        "config": str(config_path),
        "config_sha256": file_sha256(config_path),
        "image_unit": ("physical-product pass mosaics" if arguments.physical_products
                       else "frames" if arguments.frames else "stitched passes"),
        "sic_checksums": sic_checksums,
        "asi_coverage": asi_coverage(arguments.asi_root, arguments.asi_grid, arguments.start, arguments.stop),
        "data_binds": sorted({
            str(arguments.physical_products or arguments.scene_root), str(arguments.sic_root),
            str(arguments.asi_root), str(arguments.land_raster.parent),
            *([str(arguments.asi_fallback_root)] if arguments.asi_fallback_root else []),
        }),
    }
    report.update(catalogue_summary)
    write_json_atomic(run_root / "control" / "preparation-report.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
