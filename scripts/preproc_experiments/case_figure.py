"""Preprocessing experiment: the same pair in every arm. Row 1: the arm's source pass image (AOI) with its kept matches
(red) and source points of field nodes with an estimate (cyan). Row 2: zoom (default 100 km) on the area where the arms
differ most in node coverage.
Usage (rank5 env): python case_figure.py WINDOW AOI OUT.png [--pair PAIR_ID] [--zoom-km 100]
Without --pair the pair with the largest spread in match counts between arms is shown."""
import argparse, json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
ARMS = os.environ.get("ARMS", "vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia,hhhv_snr,hh_ia_ml").split(",")


def products(run):
    out = {}
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        meta = json.loads(m.read_text()); out[meta["pair_id"]] = (meta, m.with_suffix(".npz"))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("out")
    p.add_argument("--pair"); p.add_argument("--zoom-km", type=float, default=100.0)
    a = p.parse_args()
    arms = [arm for arm in ARMS if (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}").exists()]
    prods = {arm: products(f"{a.window}-{a.aoi}-{arm}") for arm in arms}
    common = set.intersection(*({k for k, (m, _) in v.items() if not m.get("compacted")} for v in prods.values()))
    if a.pair:
        pid = a.pair
    else:
        spread = {k: np.ptp([prods[arm][k][0]["match_count"] for arm in arms]) for k in common}
        pid = max(spread, key=spread.get)
    loaded = {arm: (prods[arm][pid][0], np.load(prods[arm][pid][1])) for arm in arms}
    # zoom centre: node where availability differs most between arms (smoothed over a neighbourhood)
    keys = {}
    for arm, (_, z) in loaded.items():
        for (r, c), ok, xy in zip(zip(z["grid_row"], z["grid_column"]), z["available"], z["source_xy_m"]):
            keys.setdefault((int(r), int(c)), [xy, []])[1].append(bool(ok))
    xy = np.array([v[0] for v in keys.values()]); var = np.array([np.var(v[1]) for v in keys.values()])
    score = np.array([var[np.hypot(*(xy - q).T) < 30e3].sum() for q in xy]) if len(xy) else np.zeros(0)
    centre = xy[int(np.argmax(score))] if len(xy) else None
    half = a.zoom_km * 500
    fig, axes = plt.subplots(2, len(arms), figsize=(3.2 * len(arms), 6.8))
    for k, arm in enumerate(arms):
        meta, z = loaded[arm]
        path = EXP / "passes" / a.window / a.aoi / arm / f"{meta['source_image_id']}.tiff"
        with rasterio.open(path) as src:
            step = 8
            img = src.read(1, out_shape=(src.height // step, src.width // step))
            b = src.bounds
            full = src.read(1); t = src.transform
        extent = (b.left, b.right, b.bottom, b.top)
        av = z["available"]
        for row, ax in enumerate(axes[:, k]):
            if row == 0:
                ax.imshow(img, cmap="gray", extent=extent, vmin=0, vmax=255)
            else:
                ax.imshow(full, cmap="gray", extent=extent, vmin=0, vmax=255)
            ms = z["match_source_xy_m"]
            ax.plot(*ms[:: max(1, len(ms) // 3000)].T, ".", color="red", ms=1 if row == 0 else 2)
            if row == 1:
                ref = loaded["vae"][1] if "vae" in loaded else z
                ref_ok = {(int(r), int(c)) for r, c, o in zip(ref["grid_row"], ref["grid_column"], ref["available"]) if o}
                mine = [(int(r), int(c)) in ref_ok for r, c in zip(z["grid_row"], z["grid_column"])]
                mine = np.array(mine, bool)
                ax.plot(*z["source_xy_m"][av & ~mine].T, "o", color="lime", ms=4)
                mine_keys = {(int(r), int(c)) for r, c, o in zip(z["grid_row"], z["grid_column"], av) if o}
                lost = np.array([o and (int(r), int(c)) not in mine_keys for r, c, o in
                                 zip(ref["grid_row"], ref["grid_column"], ref["available"])], bool)
                ax.plot(*ref["source_xy_m"][lost].T, "x", color="magenta", ms=4)
            if row == 1 and centre is not None:
                ax.set_xlim(centre[0] - half, centre[0] + half); ax.set_ylim(centre[1] - half, centre[1] + half)
            elif centre is not None:
                ax.add_patch(plt.Rectangle((centre[0] - half, centre[1] - half), 2 * half, 2 * half, fill=False,
                                           ec="yellow", lw=0.8))
            ax.set_xticks([]); ax.set_yticks([])
        axes[0, k].set_title(f"{arm}\n{meta['match_count']} matches, {av.mean() * 100:.0f}% nodes", fontsize=8)
    fig.suptitle(f"{a.window} {a.aoi}  {pid[:40]}... -> ...{pid[-30:]}\nred: kept matches (thinned); row 2: lime = node "
                 f"estimated here but not by vae, magenta = vae estimate this arm lacks; {a.zoom_km:.0f} km zoom where arms differ most", fontsize=8)
    fig.tight_layout(); fig.savefig(a.out, dpi=110)
    print(a.out, pid)


if __name__ == "__main__":
    main()
