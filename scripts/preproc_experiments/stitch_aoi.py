"""Preprocessing experiment, step 2 (CPU, Vega): per arm, join each acquisition pass's frames into one EPSG:3413 image
cropped to a case AOI, and write that arm-AOI run's catalogue and configuration.

Same construction as the stitched-pass trial (scripts/stitched_pass_trial/make_stitched_runs.py on stitched-pass-trial):
the pipeline's 80 m lattice, imagery.north_up_patch resampling in 1024-pixel lattice blocks, earlier frame first in
overlaps, band 2 = 0 valid / 255 invalid (valid = band-2 value < 3). The only change is the AOI crop: a 400 km AOI is
5000 x 5000 pixels, so pass images are ~25 MB instead of ~1e9 pixels and the matcher processes fit Vega (A100 40 GB,
shared host memory) with room for 4 processes. The crop edge is the same for every arm.

Pass ids (platform + absolute orbit) are the same in every arm, so runs never share a pair store.
Usage: python stitch_aoi.py CASES_JSON WINDOW ARM [--workers N] [--delete-frames]
Inputs:  $EXP/lists/frames_<window>.json, $EXP/frames/<window>/<arm>/<scene>.tiff
Outputs: $EXP/passes/<window>/<aoi>/<arm>/<pass>.tiff, $EXP/runs/<window>-<aoi>-<arm>/control/{catalogue,config}.json"""
import argparse, json, math, os, re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
PX, BLOCK = 80.0, 1024
ID = re.compile(r"^(S1[A-D])_(EW_GRD._1S..)_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{6})_([0-9A-F]{6})_")
TEMPLATE = Path(__file__).with_name("config_template.json")
MIN_VALID_SHARE = 0.02  # passes that barely touch the AOI are left out


def stitch(args):
    import rasterio
    from rasterio.transform import Affine
    from shapely.geometry import box, mapping
    from shapely.ops import unary_union
    from limosat.imagery import north_up_patch, projected_footprint
    pass_id, frames, aoi_bounds, out_path = args   # frames: [(time, path)] sorted
    aoi = box(*aoi_bounds)
    feet = [projected_footprint(p) for _, p in frames]
    union = unary_union(feet).buffer(0).intersection(aoi)
    if union.is_empty:
        return pass_id, None, 0.0, None
    minx, miny, maxx, maxy = union.bounds
    bc0, bc1 = math.floor(minx / PX / BLOCK), math.floor(maxx / PX / BLOCK)
    br0, br1 = math.floor(-maxy / PX / BLOCK), math.floor(-miny / PX / BLOCK)
    H, W = (br1 - br0 + 1) * BLOCK, (bc1 - bc0 + 1) * BLOCK
    image = np.zeros((H, W), np.uint8); valid = np.zeros((H, W), bool)
    for (_, path), foot in zip(frames, feet):
        part = foot.intersection(aoi)
        if part.is_empty:
            continue
        fx0, fy0, fx1, fy1 = part.bounds
        for br in range(math.floor(-fy1 / PX / BLOCK), math.floor(-fy0 / PX / BLOCK) + 1):
            for bc in range(math.floor(fx0 / PX / BLOCK), math.floor(fx1 / PX / BLOCK) + 1):
                centre = ((bc * BLOCK + BLOCK / 2) * PX, -(br * BLOCK + BLOCK / 2) * PX)
                p, v = north_up_patch(path, centre, BLOCK, PX, 3413, 32, 3)
                if not v.any():
                    continue
                r, c = (br - br0) * BLOCK, (bc - bc0) * BLOCK
                ti, tv = image[r:r + BLOCK, c:c + BLOCK], valid[r:r + BLOCK, c:c + BLOCK]
                fill = v & ~tv
                ti[fill] = p[fill]; tv[fill] = True
    # AOI crop on the lattice: pixel centres ((col + .5) PX, -(row + .5) PX) inside the AOI
    cols = (np.arange(W) + bc0 * BLOCK + 0.5) * PX
    rows = -(np.arange(H) + br0 * BLOCK + 0.5) * PX
    inside = ((cols >= aoi_bounds[0]) & (cols <= aoi_bounds[2]))[None, :] & \
             ((rows >= aoi_bounds[1]) & (rows <= aoi_bounds[3]))[:, None]
    valid &= inside
    if not valid.any():
        return pass_id, None, 0.0, None
    rr, cc = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    r0, r1, c0, c1 = rr[0], rr[-1] + 1, cc[0], cc[-1] + 1
    image, valid = image[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    col0, row0 = bc0 * BLOCK + c0, br0 * BLOCK + r0
    transform = Affine(PX, 0.0, (col0 + 0.5) * PX, 0.0, -PX, -(row0 + 0.5) * PX)
    share = float(valid.mean())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with rasterio.open(tmp, "w", driver="GTiff", width=image.shape[1], height=image.shape[0], count=2, dtype="uint8",
                       crs="EPSG:3413", transform=transform, tiled=True, blockxsize=512, blockysize=512,
                       compress="deflate") as dst:
        dst.write(image, 1); dst.write(np.where(valid, 0, 255).astype(np.uint8), 2)
    os.replace(tmp, out_path)
    return pass_id, mapping(union), share, image.shape


def write_run(name, features):
    run = EXP / "runs" / name
    (run / "control").mkdir(parents=True, exist_ok=True)
    (run / "logs").mkdir(exist_ok=True)
    catalogue = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:3413"}},
                 "features": sorted(features, key=lambda f: (f["properties"]["datetime"], f["id"]))}
    (run / "control/catalogue.json").write_text(json.dumps(catalogue))
    paths = {"run_id": name, "catalogue": run / "control/catalogue.json", "database": run / "outputs/limosat.sqlite",
             "output_directory": run / "outputs", "pair_product_directory": run / "work/pair-products",
             "scene_checksums": run / "control/scene-checksums.json"}
    config = json.loads(TEMPLATE.read_text())
    for key, value in paths.items():
        config[key] = str(value)
    (run / "control/config.json").write_text(json.dumps(config, indent=1, sort_keys=True))
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases"); parser.add_argument("window"); parser.add_argument("arm")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--aoi", action="append", help="only these AOI ids (repeatable)")
    parser.add_argument("--delete-frames", action="store_true", help="remove this arm's frame images afterwards")
    args = parser.parse_args()
    cases = json.loads(Path(args.cases).read_text())
    lists = json.loads((EXP / "lists" / f"frames_{args.window}.json").read_text())
    frame_dir = EXP / "frames" / args.window / args.arm
    for aoi in (a for a in cases["aois"] if args.window in a["windows"] and (not args.aoi or a["id"] in args.aoi)):
        (cx, cy), half = aoi["centre_km"], aoi["size_km"] / 2
        bounds = (1000 * (cx - half), 1000 * (cy - half), 1000 * (cx + half), 1000 * (cy + half))
        passes = {}
        for raw in lists[aoi["id"]]:
            scene = Path(raw).name.removesuffix(".zip").removesuffix(".SAFE")
            m = ID.match(scene)
            start = f"{m.group(3)[:4]}-{m.group(3)[4:6]}-{m.group(3)[6:8]}T{m.group(3)[9:11]}:{m.group(3)[11:13]}:{m.group(3)[13:15]}Z"
            passes.setdefault((m.group(1), m.group(5)), []).append((start, str(frame_dir / f"{scene}.tiff"), scene))
        # Streaming: a pass is stitched once, when all its frames exist; its catalogue feature is kept in a sidecar
        # <pass>.json so frames can be deleted between batches and the catalogue rebuilt from every stitched pass.
        pass_dir = EXP / "passes" / args.window / aoi["id"] / args.arm
        jobs, meta, waiting = [], {}, 0
        for (platform, orbit), frames in sorted(passes.items()):
            frames.sort()
            m0, m1 = ID.match(frames[0][2]), ID.match(frames[-1][2])
            pid = f"{platform}_{m0.group(2)}_{m0.group(3)}_{m1.group(4)}_{orbit}_{m0.group(6)}_PASS{len(frames):02d}"
            if (pass_dir / f"{pid}.json").exists():
                continue
            if not all(Path(p).exists() for _, p, _ in frames):
                waiting += 1
                continue
            meta[pid] = (frames, orbit)
            jobs.append((pid, [(t, p) for t, p, _ in frames], bounds, pass_dir / f"{pid}.tiff"))
        with ProcessPoolExecutor(args.workers) as pool:
            for pid, geometry, share, shape in pool.map(stitch, jobs):
                frames, orbit = meta[pid]
                out = pass_dir / f"{pid}.tiff"
                feature = None
                if geometry is not None and share >= MIN_VALID_SHARE:
                    feature = {"type": "Feature", "id": pid, "geometry": geometry, "properties": {
                        "image_id": pid, "scene_id": pid, "filename": out.name, "filepath": str(out),
                        "orbit_num": int(orbit), "datetime": frames[0][0], "frames": [f[2] for f in frames]}}
                elif out.exists():
                    out.unlink()
                pass_dir.mkdir(parents=True, exist_ok=True)
                (pass_dir / f"{pid}.json").write_text(json.dumps({"feature": feature, "valid_share": share}))
        features = [f for f in (json.loads(p.read_text())["feature"] for p in sorted(pass_dir.glob("*.json"))) if f]
        run = write_run(f"{args.window}-{aoi['id']}-{args.arm}", features)
        print(aoi["id"], args.arm, len(jobs), "passes stitched now,", waiting, "waiting for frames,",
              len(features), "in catalogue ->", run, flush=True)
    if args.delete_frames:
        for path in frame_dir.glob("*.tiff"):
            path.unlink()


if __name__ == "__main__":
    main()
