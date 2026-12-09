"""Raw matches of one pair for two arms (runs from raw_cases.sh keep every match).
Per arm: (1) source image with every raw match's source point, coloured by how it relates to that arm's field
estimate at the nearest node: agrees (displacement within AGREE_M), disagrees, or no estimate at that node;
(2) the field estimates; (3) a zoom with raw matches drawn as true-scale vectors over source image;
(4) the same zoom on the target image with match end points.
Usage (rank5 env): python raw_matches.py CASE AOI OUT.png --zoom X_KM Y_KM [--size-km 80] [--arms vae,fixmix_pf]"""
import argparse, glob, json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
AGREE_M = 1000.0
COLS = {"agrees": "#2ca02c", "disagrees": "#d62728", "no estimate": "#ff9900"}


def image(path, box=None, step=4):
    import rasterio
    from rasterio.windows import from_bounds
    with rasterio.open(path) as ds:
        if box is None:
            img, b = ds.read(1, out_shape=(ds.height // step, ds.width // step)), ds.bounds
            msk = ds.read(2, out_shape=(ds.height // step, ds.width // step))
            ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
        else:
            w = from_bounds(*box, ds.transform)
            img = ds.read(1, window=w, boundless=True, fill_value=0)
            msk = ds.read(2, window=w, boundless=True, fill_value=255)
            ext = (box[0] / 1e3, box[2] / 1e3, box[1] / 1e3, box[3] / 1e3)
    return np.ma.masked_where(msk >= 3, img), ext


def main():
    p = argparse.ArgumentParser()
    p.add_argument("case"); p.add_argument("aoi"); p.add_argument("out")
    p.add_argument("--zoom", nargs=2, type=float, required=True); p.add_argument("--size-km", type=float, default=80)
    p.add_argument("--arms", default="vae,fixmix_pf")
    a = p.parse_args()
    arms = a.arms.split(",")
    zx, zy, h = a.zoom[0] * 1e3, a.zoom[1] * 1e3, a.size_km * 500
    box = (zx - h, zy - h, zx + h, zy + h)
    fig, axes = plt.subplots(len(arms), 4, figsize=(26, 6.6 * len(arms)), squeeze=False)
    for row, arm in zip(axes, arms):
        run = EXP / "runs" / f"{a.case}-{a.aoi}-{arm}"
        metas = sorted(glob.glob(str(run / "work/pair-products/primary/*.json")))
        meta = json.loads(Path(metas[0]).read_text())
        d = np.load(metas[0][:-5] + ".npz")
        cat = {f["id"]: f["properties"]["filepath"] for f in json.loads((run / "control/catalogue.json").read_text())["features"]}
        ms, mt = d["match_source_xy_m"], d["match_target_xy_m"]
        node_xy, ok, disp = d["source_xy_m"], d["available"], d["displacement_m"]
        _, k = cKDTree(node_xy).query(ms)
        agree = ok[k] & (np.hypot(*((mt - ms) - disp[k]).T) <= AGREE_M)
        cls = np.where(~ok[k], "no estimate", np.where(agree, "agrees", "disagrees"))
        counts = {c: int((cls == c).sum()) for c in COLS}
        print(arm, meta["pair_id"][:60], "matches", len(ms), counts, "field estimates", int(ok.sum()), flush=True)
        img, ext = image(cat[meta["source_image_id"]])
        ax = row[0]
        ax.imshow(img, cmap="gray", extent=ext)
        sub = np.random.default_rng(0).permutation(len(ms))[:20000]
        for c, col in COLS.items():
            s = sub[cls[sub] == c]
            ax.scatter(ms[s, 0] / 1e3, ms[s, 1] / 1e3, s=0.4, c=col, label=f"{c} ({counts[c]})", rasterized=True)
        ax.add_patch(plt.Rectangle((box[0] / 1e3, box[1] / 1e3), a.size_km, a.size_km, fill=False, ec="cyan", lw=1.5))
        ax.legend(loc="lower left", markerscale=12, fontsize=8)
        ax.set_title(f"{arm}: {len(ms)} raw matches (source points, 20k shown)\n"
                     f"{meta['source_time_utc'][:16]} -> {meta['target_time_utc'][:16]}", fontsize=10)
        ax = row[1]
        ax.imshow(img, cmap="gray", extent=ext)
        sp = np.hypot(*disp[ok].T)
        sc = ax.scatter(node_xy[ok, 0] / 1e3, node_xy[ok, 1] / 1e3, c=sp / 1e3, s=4, cmap="plasma",
                        vmin=0, vmax=max(1.0, float(np.percentile(sp, 95)) / 1e3) if ok.any() else 1)
        plt.colorbar(sc, ax=ax, fraction=0.046, label="field drift (km)")
        ax.set_title(f"{arm}: {int(ok.sum())} field estimates (4 km nodes)", fontsize=10)
        zin = (ms[:, 0] > box[0]) & (ms[:, 0] < box[2]) & (ms[:, 1] > box[1]) & (ms[:, 1] < box[3])
        for ax, key, pts in ((row[2], "source_image_id", ms), (row[3], "target_image_id", mt)):
            zimg, zext = image(cat[meta[key]], box)
            ax.imshow(zimg, cmap="gray", extent=zext)
            for c, col in COLS.items():
                s = zin & (cls == c)
                if key == "source_image_id":
                    ax.quiver(ms[s, 0] / 1e3, ms[s, 1] / 1e3, (mt - ms)[s, 0] / 1e3, (mt - ms)[s, 1] / 1e3, color=col,
                              angles="xy", scale_units="xy", scale=1, width=0.0015, headwidth=2)
                else:
                    ax.scatter(pts[s, 0] / 1e3, pts[s, 1] / 1e3, s=2, c=col)
            ax.set_xlim(zext[:2]); ax.set_ylim(zext[2:])
            ax.set_title(f"zoom {a.size_km:.0f} km, {'source + true-scale match vectors' if key.startswith('source') else 'target + match end points'}"
                         f" ({int(zin.sum())} matches)", fontsize=10)
        for ax in row:
            ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(a.out, dpi=75)


if __name__ == "__main__":
    main()
