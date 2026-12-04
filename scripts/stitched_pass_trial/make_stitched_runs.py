"""Stitched-pass trial (4-5 Dec 2026): for a one-week window, make two runs with identical settings
(production matcher, gated fallback via refield):
  <name>-frames    the catalogue's frames as they are (baseline; pairs mostly reused from the shared pair store)
  <name>-stitched  every acquisition pass (platform + absolute orbit) joined into one EPSG:3413 GeoTIFF
The stitched image is built on the pipeline's own 80 m lattice (pixel centres at (i + 0.5) * 80 m) with the pipeline's
own resampling (imagery.north_up_patch, 1024-pixel lattice blocks as in ProjectedPatchCache) and an affine transform
whose integer pixel coordinates fall on those centres, so the matcher sees exactly the pixels it would have sampled
from the frames: the only difference is that adjacent frames now form one image. Overlaps: earlier frame first.
Band 2: 0 valid, 255 invalid (valid = band-2 value < 3, the production scene_mask_invalid_from).
Usage: python make_stitched_runs.py NAME TEMPLATE_RUN BEFORE_YYYYMMDD [WORKERS]"""
import json, math, os, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

B = Path("/cluster/work/projects/nn9878k/seachu/method-neutral-benchmark/efficientloftr-production")
OUT_IMAGES = Path("/cluster/work/projects/nn9878k/seachu/limosat_staging/stitched_passes")
GATED = {"refield": True, "strong_match_score": 0.0, "fallback_neighbour_count": 24,
         "fallback_minimum_agreeing_matches": 10, "fallback_agreement_distance_m": 500.0}
PX, BLOCK = 80.0, 1024
ID = re.compile(r"^(S1[A-D])_(EW_GRD._1S..)_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_")


def make_run(name, template, catalogue, sums):
    R = B / name
    (R / "control").mkdir(parents=True, exist_ok=True); (R / "logs").mkdir(exist_ok=True)
    (R / "control/catalogue.json").write_text(json.dumps(catalogue))
    if sums is not None:
        (R / "control/scene-checksums.json").write_text(json.dumps(sums))
    c = json.loads((B / template / "control/config.json").read_text())
    c["run_id"] = name
    for k in ("output_directory", "database", "pair_product_directory", "catalogue", "scene_checksums"):
        if isinstance(c.get(k), str):
            c[k] = c[k].replace(template, name)
    c["field"].update(GATED)
    (R / "control/config.json").write_text(json.dumps(c, indent=1, sort_keys=True))
    return R


def stitch(args):
    import rasterio
    from rasterio.transform import Affine
    from shapely.geometry import mapping
    from shapely.ops import unary_union
    from limosat.imagery import north_up_patch, projected_footprint
    pass_id, frames, out_path = args   # frames: [(time, path)] sorted
    feet = [projected_footprint(p) for _, p in frames]
    union = unary_union(feet).buffer(0)
    minx, miny, maxx, maxy = union.bounds
    # lattice blocks as ProjectedPatchCache: pixel (row r, col c) centre at ((c + .5) PX, -(r + .5) PX)
    bc0, bc1 = math.floor(minx / PX / BLOCK), math.floor(maxx / PX / BLOCK)
    br0, br1 = math.floor(-maxy / PX / BLOCK), math.floor(-miny / PX / BLOCK)
    H, Wd = (br1 - br0 + 1) * BLOCK, (bc1 - bc0 + 1) * BLOCK
    image = np.zeros((H, Wd), np.uint8); valid = np.zeros((H, Wd), bool)
    for (_, path), foot in zip(frames, feet):
        fx0, fy0, fx1, fy1 = foot.bounds
        for br in range(math.floor(-fy1 / PX / BLOCK), math.floor(-fy0 / PX / BLOCK) + 1):
            for bc in range(math.floor(fx0 / PX / BLOCK), math.floor(fx1 / PX / BLOCK) + 1):
                centre = ((bc * BLOCK + BLOCK / 2) * PX, -(br * BLOCK + BLOCK / 2) * PX)
                p, v = north_up_patch(path, centre, BLOCK, PX, 3413, 32, 3)
                if not v.any(): continue
                r, c = (br - br0) * BLOCK, (bc - bc0) * BLOCK
                tgt_i, tgt_v = image[r:r + BLOCK, c:c + BLOCK], valid[r:r + BLOCK, c:c + BLOCK]
                fill = v & ~tgt_v
                tgt_i[fill] = p[fill]; tgt_v[fill] = True
    # crop to the valid extent (whole rows / columns) to keep files small
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    image, valid = image[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    col0, row0 = bc0 * BLOCK + c0, br0 * BLOCK + r0
    # continuous pixel coordinate (x - x0) / PX equals the integer index k at the centre of lattice pixel col0 + k
    transform = Affine(PX, 0.0, (col0 + 0.5) * PX, 0.0, -PX, -(row0 + 0.5) * PX)
    tmp = str(out_path) + ".tmp"
    with rasterio.open(tmp, "w", driver="GTiff", width=image.shape[1], height=image.shape[0], count=2, dtype="uint8",
                       crs="EPSG:3413", transform=transform, tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate", BIGTIFF="IF_SAFER") as dst:
        dst.write(image, 1); dst.write(np.where(valid, 0, 255).astype(np.uint8), 2)
    os.replace(tmp, out_path)
    return pass_id, mapping(union), float(valid.mean()), image.shape


def main(name, template, before, workers=16):
    from limosat.catalog import load_catalogue
    from limosat.config import load_config
    from limosat.pair_identity import write_scene_checksums
    tdir = B / template / "control"
    cat = json.loads((tdir / "catalogue.json").read_text())
    sums = json.loads((tdir / "scene-checksums.json").read_text())
    feats = [f for f in cat["features"] if f["properties"]["scene_id"].split("_")[4][:8] < before]
    missing = [f["properties"]["filepath"] for f in feats if not os.path.exists(f["properties"]["filepath"])]
    if missing:
        raise SystemExit(f"{len(missing)} scenes missing, e.g. {missing[0]}")
    keep = {f["properties"]["scene_id"] for f in feats} | {str(f["properties"]["image_id"]) for f in feats}
    frames_cat = dict(cat, features=feats)
    frames_sums = dict(sums, images={k: v for k, v in sums["images"].items() if k in keep}) if isinstance(sums.get("images"), dict) else sums
    make_run(f"{name}-frames", template, frames_cat, frames_sums)
    # passes
    passes = {}
    for f in feats:
        p = f["properties"]; m = ID.match(p["scene_id"])
        passes.setdefault((m.group(1), m.group(5)), []).append((p["datetime"], p["filepath"], p["scene_id"], p))
    out_dir = OUT_IMAGES / name; out_dir.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], {}
    for (plat, orbit), fr in sorted(passes.items()):
        fr.sort()
        m0, m1 = ID.match(fr[0][2]), ID.match(fr[-1][2])
        pid = f"{plat}_{m0.group(2)}_{m0.group(3)}_{m1.group(4)}_{orbit}_{m0.group(6)}_PASS{len(fr):02d}"
        meta[pid] = (fr, plat, orbit)
        jobs.append((pid, [(t, path) for t, path, _, _ in fr], out_dir / f"{pid}.tiff"))
    print(name, len(feats), "frames in", len(jobs), "passes", flush=True)
    features = []
    with ProcessPoolExecutor(workers) as ex:
        for k, (pid, geom, share, shape) in enumerate(ex.map(stitch, jobs)):
            fr, plat, orbit = meta[pid]
            features.append({"type": "Feature", "id": pid, "geometry": geom, "properties": {
                "image_id": pid, "scene_id": pid, "filename": f"{pid}.tiff", "filepath": str(out_dir / f"{pid}.tiff"),
                "orbit_num": int(orbit), "datetime": fr[0][0], "frames": [x[2] for x in fr]}})
            print(k, pid, len(fr), "frames", shape, f"valid {share:.2f}", flush=True)
    features.sort(key=lambda f: (f["properties"]["datetime"], f["id"]))
    stitched_cat = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:3413"}}, "features": features}
    R = make_run(f"{name}-stitched", template, stitched_cat, None)
    config = load_config(R / "control/config.json")
    write_scene_checksums(load_catalogue(config.catalogue, config.analysis_epsg).chronological(), R / "control/scene-checksums.json", workers=workers)
    print("done", name, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:]))
