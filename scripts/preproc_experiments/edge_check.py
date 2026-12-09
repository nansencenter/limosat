"""Swath-edge artefact check: inside the band-2 valid mask, pass images can carry a strip of zero pixels (frame
no-data border, HH sigma0 = 0) that the matcher may match edge-to-edge. A node is flagged when its source position is
within EDGE_KM of a zero pixel in the source image AND its target position within EDGE_KM of one in the target image.
Zero strips are taken from IMAGE_ARM's pass images (geometry is the same for every arm).
Usage (rank5 env): python edge_check.py WINDOW AOI [--arms vae,fixmix_pf] [--image-arm fixmix_pf]"""
import argparse, json, os
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
EDGE_KM = 2.0


def zero_near(path, cache={}):
    if path in cache:
        return cache[path]
    import rasterio
    from scipy import ndimage as ndi
    with rasterio.open(path) as ds:
        img, msk, tr = ds.read(1), ds.read(2), ds.transform
    zero = (img == 0) & (msk < 3)
    # only large zero areas (strips), not single dark pixels: open with a 3x3 then dilate by EDGE_KM
    zero = ndi.binary_opening(zero, np.ones((3, 3)))
    near = ndi.binary_dilation(zero, iterations=int(EDGE_KM * 1000 / 80))
    cache.clear(); cache[path] = (near, tr)
    return near, tr


def flag(path, xy):
    near, tr = zero_near(path)
    col, row = ~tr * (xy[:, 0], xy[:, 1])
    r, c = np.floor(row).astype(int), np.floor(col).astype(int)
    inside = (r >= 0) & (r < near.shape[0]) & (c >= 0) & (c < near.shape[1])
    out = np.zeros(len(xy), bool)
    out[inside] = near[r[inside], c[inside]]
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("window"); p.add_argument("aoi")
    p.add_argument("--arms", default="vae,fixmix_pf"); p.add_argument("--image-arm", default="fixmix_pf")
    a = p.parse_args()
    run_img = EXP / "runs" / f"{a.window}-{a.aoi}-{a.image_arm}"
    cat = {f["id"]: f["properties"]["filepath"] for f in json.loads((run_img / "control/catalogue.json").read_text())["features"]}
    for arm in a.arms.split(","):
        n_ok = n_edge = 0
        metas = sorted((EXP / "runs" / f"{a.window}-{a.aoi}-{arm}" / "work/pair-products/primary").glob("*.json"))
        metas.sort(key=lambda m: json.loads(m.read_text())["source_image_id"])
        for m in metas:
            meta = json.loads(m.read_text())
            src, tgt = cat.get(meta["source_image_id"]), cat.get(meta["target_image_id"])
            if not (src and tgt and Path(src).exists() and Path(tgt).exists()):
                continue
            d = np.load(m.with_suffix(".npz"))
            ok = d["available"]
            xy, dp = d["source_xy_m"][ok], d["displacement_m"][ok]
            if not len(xy):
                continue
            e = flag(src, xy)
            e[e] = flag(tgt, (xy + dp)[e])
            n_ok += ok.sum(); n_edge += e.sum()
        print(f"{a.window} {a.aoi} {arm:12s} nodes with estimate {n_ok:8d}  edge-to-edge {n_edge:7d} "
              f"({100 * n_edge / max(n_ok, 1):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
