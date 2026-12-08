"""Preprocessing experiment: an arm's thin-match cells (density.py definition) drawn on that arm's source and target pass
images, next to a reference arm's images, to see what the image looks like where matching thins out.
Usage (rank5 env): python thin_overlay.py WINDOW AOI PAIR_ID OUT.png [--arm vae] [--ref hh] [--cell-km 5]"""
import argparse, json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
ARMS = ["vae", "vae_hvtex", "hh", "hh_ia", "hh_ia_noclahe", "hh_ia_lee", "hvtex_ia"]


def product(run, pid):
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        meta = json.loads(m.read_text())
        if meta["pair_id"] == pid:
            return meta, np.load(m.with_suffix(".npz"))
    raise SystemExit(f"{pid} not in {run}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("pair"); p.add_argument("out")
    p.add_argument("--arm", default="vae"); p.add_argument("--ref", default="hh"); p.add_argument("--cell-km", type=float, default=5.0)
    a = p.parse_args()
    cases = json.loads((EXP / "code/cases.json").read_text())
    aoi = next(x for x in cases["aois"] if x["id"] == a.aoi)
    (cx, cy), h = aoi["centre_km"], aoi["size_km"] / 2
    ex = np.arange(cx - h, cx + h + 1e-6, a.cell_km) * 1e3; ey = np.arange(cy - h, cy + h + 1e-6, a.cell_km) * 1e3
    arms = [arm for arm in ARMS if (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}").exists()]
    hist = {}
    for arm in arms:
        meta, z = product(f"{a.window}-{a.aoi}-{arm}", a.pair)
        hist[arm] = np.histogram2d(*z["match_source_xy_m"].T, [ex, ey])[0].T
    ref = np.median(np.stack(list(hist.values())), axis=0)
    thin = (hist[a.arm] < 0.5 * ref) & (ref >= 5)
    meta, _ = product(f"{a.window}-{a.aoi}-{a.arm}", a.pair)
    fig, axes = plt.subplots(2, 2, figsize=(12, 11))
    for col, arm in enumerate([a.arm, a.ref]):
        for row, key in enumerate(["source_image_id", "target_image_id"]):
            path = EXP / "passes" / a.window / a.aoi / arm / f"{meta[key]}.tiff"
            with rasterio.open(path) as src:
                img = src.read(1, out_shape=(src.height // 4, src.width // 4)); b = src.bounds
            ax = axes[row, col]
            ax.imshow(img, cmap="gray", extent=(b.left, b.right, b.bottom, b.top), vmin=0, vmax=255)
            if row == 0:
                limits = (b.left, b.right, b.bottom, b.top)
            ax.set_xlim(limits[0], limits[1]); ax.set_ylim(limits[2], limits[3])
            if True:
                ys, xs = np.nonzero(thin)
                for i, j in zip(ys, xs):
                    ax.add_patch(plt.Rectangle((ex[j], ey[i]), a.cell_km * 1e3, a.cell_km * 1e3, fill=False, ec="red", lw=0.6))
            ax.set_title(f"{arm} {'source' if row == 0 else 'target'} {meta[key][:32]}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.window} {a.aoi}: red = cells where {a.arm} has < half the median-of-arms matches "
                 f"(source-image positions; both rows on the source extent, so the target row shows where the target pass's seams fall)", fontsize=9)
    fig.tight_layout(); fig.savefig(a.out, dpi=100)
    print(a.out, int(thin.sum()), "thin cells")


if __name__ == "__main__":
    main()
