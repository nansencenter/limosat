"""M2 gate (Vega): read-time recipe runs that mirror the stored per-frame fixmix runs (fixmix_pf) of the preprocessing
experiments, pass for pass.

For every pass in a stored run's catalogue: one mosaic manifest (limosat/mosaic.py) over the physical products of the
same frames, with the stored pass image's lattice extent and the AOI as clip bounds, so the matcher sees the same
domain. The run copies the stored run's configuration and catalogue (ids, footprints, times), with each image path
pointing at its manifest instead of the stitched image. Nothing else changes, so pair ids are shared and the two runs
compare pair for pair (step1_score.py --ref fixmix_pf --arm <arm>).

Usage (limosat env): python build_mosaic_runs.py --window jul --aoi P1-fram --phys DIR --arm fixmix_rt
                     [--quantisation u16|u8] [--ref-arm fixmix_pf]"""
import argparse, hashlib, json, os
from pathlib import Path

import rasterio

from limosat import mosaic

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
PX = 80.0


def sha256(path, cache):
    key = str(path)
    stat = os.stat(path)
    rec = cache.get(key)
    if rec and rec["size"] == stat.st_size and rec["mtime_ns"] == stat.st_mtime_ns:
        return rec["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    cache[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest.hexdigest()}
    return cache[key]["sha256"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--window", required=True); p.add_argument("--aoi", required=True)
    p.add_argument("--phys", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--quantisation", default="u16"); p.add_argument("--ref-arm", default="fixmix_pf")
    p.add_argument("--manifest-root", default=str(EXP / "rt" / "manifests"))
    a = p.parse_args()
    ref = EXP / "runs" / f"{a.window}-{a.aoi}-{a.ref_arm}"
    catalogue = json.loads((ref / "control/catalogue.json").read_text())
    config = json.loads((ref / "control/config.json").read_text())
    cases = json.loads((EXP / "code/cases.json").read_text())
    aoi = next(x for x in cases["aois"] if x["id"] == a.aoi)
    (cx, cy), half = aoi["centre_km"], aoi["size_km"] / 2
    clip = (1000 * (cx - half), 1000 * (cy - half), 1000 * (cx + half), 1000 * (cy + half))
    cache_path = Path(a.phys) / "sha256.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    out_dir = Path(a.manifest_root) / a.window / a.aoi / a.arm
    out_dir.mkdir(parents=True, exist_ok=True)
    missing, features = [], []
    for feature in catalogue["features"]:
        props = feature["properties"]
        frames = []
        for scene in props["frames"]:
            path = Path(a.phys) / f"{scene}.tif"
            if not path.exists():
                missing.append(scene); continue
            start = f"{scene[17:21]}-{scene[21:23]}-{scene[23:25]}T{scene[26:28]}:{scene[28:30]}:{scene[30:32]}Z"
            frames.append({"path": str(path), "sha256": sha256(path, cache), "start": start})
        with rasterio.open(props["filepath"]) as src:
            t, width, height = src.transform, src.width, src.height
        col0, row0 = round(t.c / PX - 0.5), round(-t.f / PX - 0.5)
        manifest = out_dir / f"{feature['id']}{mosaic.SUFFIX}"
        mosaic.write_manifest(manifest, feature["id"], frames, {"quantisation": a.quantisation}, col0, row0, width,
                              height, clip, extra={"mirrors": props["filepath"]})
        new = json.loads(json.dumps(feature))
        new["properties"]["filepath"] = str(manifest)
        new["properties"]["filename"] = manifest.name
        features.append(new)
    cache_path.write_text(json.dumps(cache))
    run = EXP / "runs" / f"{a.window}-{a.aoi}-{a.arm}"
    (run / "control").mkdir(parents=True, exist_ok=True); (run / "logs").mkdir(exist_ok=True)
    (run / "control/catalogue.json").write_text(json.dumps({**catalogue, "features": features}))
    paths = {"run_id": run.name, "catalogue": run / "control/catalogue.json", "database": run / "outputs/limosat.sqlite",
             "output_directory": run / "outputs", "pair_product_directory": run / "work/pair-products",
             "scene_checksums": run / "control/scene-checksums.json"}
    for key, value in paths.items():
        config[key] = str(value)
    # manifests were (re)written: recorded checksums of earlier manifest files no longer apply
    Path(paths["scene_checksums"]).unlink(missing_ok=True)
    (run / "control/config.json").write_text(json.dumps(config, indent=1, sort_keys=True))
    print(f"{run.name}: {len(features)} passes, {len(missing)} frames without a product {missing[:3]}")


if __name__ == "__main__":
    main()
