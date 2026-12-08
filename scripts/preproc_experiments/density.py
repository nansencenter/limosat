"""Preprocessing experiment: where the matches are, not just how many. Matches are binned into CELL_KM cells on the
source image. For each cell and pair the reference is the median count over arms; a cell is 'thin' for an arm when
the arm has less than half that reference (cells with reference < MIN_REF matches are ignored), and 'empty' when the
arm has no match where the reference has >= MIN_REF.
Numbers (all pairs pooled): thin%, empty% per arm. Figure (one pair, default the pair with the most thin cells in
vae): row 1 matches per cell (log), row 2 arm / median-of-arms (blue = thinner, red = denser).
Usage (rank5 env): python density.py WINDOW AOI OUT.png [--pair ID] [--cell-km 5]"""
import argparse, json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
ARMS = os.environ.get("ARMS", "vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia,hhhv_snr,hh_ia_ml").split(",")
MIN_REF = 5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("out")
    p.add_argument("--pair"); p.add_argument("--cell-km", type=float, default=5.0)
    a = p.parse_args()
    cases = json.loads((EXP / "code/cases.json").read_text())
    aoi = next(x for x in cases["aois"] if x["id"] == a.aoi)
    (cx, cy), h = aoi["centre_km"], aoi["size_km"] / 2
    edges_x = np.arange(cx - h, cx + h + 1e-6, a.cell_km) * 1e3
    edges_y = np.arange(cy - h, cy + h + 1e-6, a.cell_km) * 1e3
    arms = [arm for arm in ARMS if (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}").exists()]
    counts = {}   # pair -> arm -> 2D counts
    for arm in arms:
        for m in (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}" / "work/pair-products/primary").glob("*.json"):
            pid = json.loads(m.read_text())["pair_id"]
            z = np.load(m.with_suffix(".npz"))
            if "match_cells" in z.files and a.cell_km == 5.0:      # compacted run (compact_run.py)
                counts.setdefault(pid, {})[arm] = z["match_cells"].astype(float)
            else:
                xy = z["match_source_xy_m"]
                counts.setdefault(pid, {})[arm] = np.histogram2d(xy[:, 0], xy[:, 1], [edges_x, edges_y])[0].T
    pairs = [k for k, v in counts.items() if len(v) == len(arms)]
    thin = {arm: 0 for arm in arms}; empty = {arm: 0 for arm in arms}; cells = 0; per_pair_thin = {}
    for pid in pairs:
        stack = np.stack([counts[pid][arm] for arm in arms])
        ref = np.median(stack, axis=0); use = ref >= MIN_REF
        cells += int(use.sum())
        for k, arm in enumerate(arms):
            t = (stack[k] < 0.5 * ref) & use
            thin[arm] += int(t.sum()); empty[arm] += int(((stack[k] == 0) & use).sum())
            if arm == "vae":
                per_pair_thin[pid] = int(t.sum())
    out = EXP / "scores"; out.mkdir(exist_ok=True)
    rows = {arm: {"thin_pct": 100 * thin[arm] / max(cells, 1), "empty_pct": 100 * empty[arm] / max(cells, 1)} for arm in arms}
    (out / f"{a.window}-{a.aoi}-density.json").write_text(json.dumps({"cell_km": a.cell_km, "cells": cells, "pairs": len(pairs),
                                                                     "rows": rows}, indent=1))
    print(f"{a.window} {a.aoi}: {len(pairs)} pairs, {cells} pair-cells of {a.cell_km:g} km with >= {MIN_REF} matches in the "
          f"median arm")
    print(f"{'arm':15s} {'thin%':>6s} {'empty%':>7s}   (thin: < half the median-of-arms count)")
    for arm, r in rows.items():
        print(f"{arm:15s} {r['thin_pct']:6.2f} {r['empty_pct']:7.2f}")
    pid = a.pair or (max(per_pair_thin, key=per_pair_thin.get) if per_pair_thin else pairs[0])
    stack = np.stack([counts[pid][arm] for arm in arms]); ref = np.median(stack, axis=0)
    fig, axes = plt.subplots(2, len(arms), figsize=(3.0 * len(arms), 6.4))
    extent = (edges_x[0], edges_x[-1], edges_y[0], edges_y[-1])
    vmax = max(stack.max(), 2)
    for k, arm in enumerate(arms):
        c = np.where(stack[k] > 0, stack[k], np.nan)
        axes[0, k].imshow(c, origin="lower", extent=extent, norm=LogNorm(1, vmax), cmap="viridis")
        ratio = np.where(ref >= MIN_REF, np.log2((stack[k] + 1) / (ref + 1)), np.nan)
        axes[1, k].imshow(ratio, origin="lower", extent=extent, norm=TwoSlopeNorm(0, -2, 2), cmap="RdBu_r")
        axes[0, k].set_title(f"{arm}\nthin {100 * ((stack[k] < 0.5 * ref) & (ref >= MIN_REF)).sum() / max((ref >= MIN_REF).sum(), 1):.1f}% "
                             f"of cells", fontsize=8)
        for ax in axes[:, k]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.window} {a.aoi} {pid[:46]}... | row 1: matches per {a.cell_km:g} km cell (log); row 2: log2(arm / "
                 f"median of arms), blue = thinner than the other arms", fontsize=8)
    fig.tight_layout(); fig.savefig(a.out, dpi=110)
    print(a.out, pid)


if __name__ == "__main__":
    main()
