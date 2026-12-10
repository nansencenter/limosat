"""One-pair diagnostic (10 Dec): jnt_v2t20 estimates over the source image, coloured by the option-1 water test, plus
per-node ASI and SAR water probability, plus each estimate's departure from the local median of its own field.
Usage: python pair_water_view.py WINDOW AOI PAIR_ID OUT.png [--arm jnt_v2t20]"""
import argparse, json, pickle, sys
from pathlib import Path

import numpy as np

import step1_score as s
import water_mask as wm

sys.modules["__main__"].LogisticRegression = wm.LogisticRegression


def main():
    p = argparse.ArgumentParser()
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("pid"); p.add_argument("out")
    p.add_argument("--arm", default="jnt_v2t20")
    a = p.parse_args()
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from scipy.spatial import cKDTree
    clf = pickle.load(open(wm.EXP / "train/water_sar_logreg.pkl", "rb"))
    A = wm.products(f"{a.window}-{a.aoi}-{a.arm}")
    meta, npz = A[a.pid]
    d = np.load(npz); ok = d["available"]; xy = d["source_xy_m"]; dp = d["displacement_m"]
    sic = s._sic_nodes(npz, meta)
    f = wm.features(a.window, a.aoi, meta["source_image_id"], xy)
    pw = np.full(len(xy), np.nan); good = np.isfinite(f).all(1)
    pw[good] = clf.predict_proba(f[good])[:, 1]
    flag = ok & (sic <= wm.ASI_MAX) & (pw > 0.5)
    # departure from the local median of the same field (15 km, excluding self)
    tree = cKDTree(xy[ok]); dok = dp[ok]; dev = np.full(len(xy), np.nan)
    for k in np.flatnonzero(ok):
        nb = [n for n in tree.query_ball_point(xy[k], 15000.0) if np.hypot(*(xy[ok][n] - xy[k])) > 1]
        if len(nb) >= 3:
            dev[k] = np.hypot(*(dp[k] - np.median(dok[nb], 0))) / 1e3
    with rasterio.open(wm.EXP / "passes" / a.window / a.aoi / "fixmix_pf" / f"{meta['source_image_id']}.tiff") as ds:
        img = ds.read(1, out_shape=(ds.height // 4, ds.width // 4)); b = ds.bounds
    ext = (b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3)
    fig, axs = plt.subplots(1, 4, figsize=(26, 7))
    for ax in axs:
        ax.imshow(np.ma.masked_equal(img, 0), cmap="gray", extent=ext)
    sel = (np.arange(len(xy)) % 3) == 0
    sp = np.hypot(*dp[ok].T) / 1e3; scale = max(np.percentile(sp, 90), 0.5) / 10.0
    for m, col, lab in ((ok & ~flag, "yellow", "kept"), (flag, "red", "flagged water (ASI<=15 and SAR water)")):
        mm = m & sel
        axs[0].quiver(xy[mm, 0] / 1e3, xy[mm, 1] / 1e3, dp[mm, 0] / 1e3, dp[mm, 1] / 1e3, color=col, angles="xy",
                      scale_units="xy", scale=scale, width=0.002, label=f"{lab} ({int(m.sum())})")
    axs[0].legend(loc="lower left", fontsize=8)
    axs[0].set_title(f"{a.arm} estimates, {meta['source_time_utc'][:16]} -> {meta['target_time_utc'][:16]}\n"
                     f"p90 drift {np.percentile(sp, 90):.1f} km drawn as 10 km; every 3rd node")
    for ax, v, title, cmap, lim in ((axs[1], sic, "AMSR2 ASI (%) at estimates", "viridis", (0, 100)),
                                    (axs[2], pw, "SAR water probability at estimates", "magma", (0, 1)),
                                    (axs[3], dev, "|d - local median of own field| (km)", "plasma", (0, 5))):
        im = ax.scatter(xy[ok, 0] / 1e3, xy[ok, 1] / 1e3, c=v[ok], s=3, cmap=cmap, vmin=lim[0], vmax=lim[1])
        plt.colorbar(im, ax=ax, fraction=0.04); ax.set_title(title)
    for ax in axs:
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_xlabel("x (km, EPSG:3413)")
    fig.tight_layout(); fig.savefig(a.out, dpi=90)
    print(f"{ok.sum()} estimates, {flag.sum()} flagged; ASI<=15: {(ok & (sic <= 15)).sum()}; "
          f"median dev kept {np.nanmedian(dev[ok & ~flag]):.2f} km, flagged {np.nanmedian(dev[flag]) if flag.any() else np.nan:.2f} km")


if __name__ == "__main__":
    main()
