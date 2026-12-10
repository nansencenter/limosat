"""Where the test arm gains over the reference: per AOI, coverage of each arm on CELL_KM cells (share of pair-node
opportunities with an estimate, all primary pairs pooled), their difference, and one example pair's drift vectors
(both arms / test only / reference only) over the test arm's source image.
Usage (rank5 env): python spatial_gain.py WINDOW OUT.png [--ref vae] [--arm fixmix_pf] [--aoi ID ...] [--cases FILE]"""
import argparse, json, os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
HERE = Path(__file__).resolve().parent
CELL_KM, MIN_OPP, STEP = 10.0, 20, 3


def load(run):
    out = {}
    for m in sorted((EXP / "runs" / run / "work/pair-products/primary").glob("*.json")):
        meta = json.loads(m.read_text())
        d = np.load(m.with_suffix(".npz"))
        out[meta["pair_id"]] = dict(meta=meta, rc=d["grid_row"].astype(np.int64) * 100000 + d["grid_column"],
                                    xy=d["source_xy_m"], disp=d["displacement_m"], ok=d["available"])
    return out


def joined(ref, arm, pid):
    a, b = ref[pid], arm[pid]
    common, ia, ib = np.intersect1d(a["rc"], b["rc"], return_indices=True)
    return a["xy"][ia], a["ok"][ia], b["ok"][ib], a["disp"][ia], b["disp"][ib]


def example(ax, a, aoi, ref, arm, pid, what, ext):
    """One pair's drift vectors (both / test only / reference only) over the test arm's source image."""
    meta = arm[pid]["meta"]
    cat = json.loads((EXP / "runs" / f"{a.window}-{aoi}-{a.arm}" / "control/catalogue.json").read_text())
    path = next((f["properties"]["filepath"] for f in cat["features"] if f["id"] == meta["source_image_id"]), None)
    if not (path and Path(path).exists()):   # rendered test images may be deleted: show the fixmix_pf pass instead
        path = str(EXP / "passes" / a.window / aoi / "fixmix_pf" / f"{meta['source_image_id']}.tiff")
    if path and path.endswith(".mosaic.json") and Path(path).exists():   # read-time image (raw-to-drift M2)
        from limosat import mosaic
        m = mosaic.load_manifest(path)
        full, valid = mosaic.render_window(m, m.col0, m.row0, m.width, m.height)
        img = np.where(valid, full, 0)[::4, ::4]
        px = m.pixel_m
        left, top = m.col0 * px, -m.row0 * px
        ax.imshow(np.ma.masked_equal(img, 0), cmap="gray",
                  extent=(left / 1e3, (left + m.width * px) / 1e3, (top - m.height * px) / 1e3, top / 1e3))
    elif path and Path(path).exists():
        import rasterio
        with rasterio.open(path) as ds:
            img = ds.read(1, out_shape=(ds.height // 4, ds.width // 4))
            b = ds.bounds
        ax.imshow(np.ma.masked_equal(img, 0), cmap="gray", extent=(b.left / 1e3, b.right / 1e3, b.bottom / 1e3, b.top / 1e3))
    xy, ok_r, ok_a, d_r, d_a = joined(ref, arm, pid)
    sel = (np.arange(len(xy)) % STEP) == 0
    both = ok_r | ok_a
    speed = np.hypot(*np.where(ok_a[:, None], d_a, d_r)[both].T) / 1e3 if both.any() else np.ones(1)
    med_km, p90_km = float(np.median(speed)), float(np.percentile(speed, 90))
    # p90 drift drawn as a 10 km arrow (a median-based scale blew up pairs with much stationary fast ice)
    scale = max(p90_km, 0.5) / 10.0
    for mask, dd, col, lab in ((ok_r & ok_a, d_a, "yellow", "both"), (ok_a & ~ok_r, d_a, "red", f"{a.arm} only"),
                               (ok_r & ~ok_a, d_r, "cyan", f"{a.ref} only")):
        m = mask & sel
        ax.quiver(xy[m, 0] / 1e3, xy[m, 1] / 1e3, dd[m, 0] / 1e3, dd[m, 1] / 1e3, color=col, angles="xy",
                  scale_units="xy", scale=scale, width=0.002, label=f"{lab} ({int(mask.sum())})")
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"pair with {what}: {meta['source_time_utc'][:16]} -> {meta['target_time_utc'][:16]}\n"
                 f"drift median {med_km:.1f}, p90 {p90_km:.1f} km (p90 drawn as 10 km); every {STEP}rd node", fontsize=9)




def main():
    p = argparse.ArgumentParser()
    p.add_argument("window"); p.add_argument("out")
    p.add_argument("--ref", default="vae"); p.add_argument("--arm", default="fixmix_pf")
    p.add_argument("--aoi", action="append"); p.add_argument("--cases", default=str(HERE / "cases.json"))
    a = p.parse_args()
    cases = {c["id"]: c for c in json.loads(Path(a.cases).read_text())["aois"]}
    aois = a.aoi or [r.name[len(a.window) + 1:-len(a.arm) - 1] for r in sorted((EXP / "runs").glob(f"{a.window}-*-{a.arm}"))]
    fig, axes = plt.subplots(len(aois), 5, figsize=(27.5, 5.6 * len(aois)), squeeze=False)
    for row, aoi in zip(axes, aois):
        (cx, cy), half = cases[aoi]["centre_km"], cases[aoi]["size_km"] / 2
        x0, y0, n = 1000 * (cx - half), 1000 * (cy - half), int(round(2 * half / CELL_KM))
        ref, arm = load(f"{a.window}-{aoi}-{a.ref}"), load(f"{a.window}-{aoi}-{a.arm}")
        pairs = sorted(set(ref) & set(arm))
        opp, n_ref, n_arm = (np.zeros((n, n)) for _ in range(3))
        best, best_gain, worst, worst_gain = None, -10**9, None, 10**9
        for pid in pairs:
            xy, ok_r, ok_a, _, _ = joined(ref, arm, pid)
            i = np.clip(((xy[:, 1] - y0) / (CELL_KM * 1000)).astype(int), 0, n - 1)
            j = np.clip(((xy[:, 0] - x0) / (CELL_KM * 1000)).astype(int), 0, n - 1)
            np.add.at(opp, (i, j), 1); np.add.at(n_ref, (i, j), ok_r); np.add.at(n_arm, (i, j), ok_a)
            gain = int(ok_a.sum()) - int(ok_r.sum())
            if gain > best_gain:
                best, best_gain = pid, gain
            if gain < worst_gain:
                worst, worst_gain = pid, gain
        with np.errstate(invalid="ignore", divide="ignore"):
            c_ref = np.where(opp >= MIN_OPP, 100 * n_ref / opp, np.nan)
            c_arm = np.where(opp >= MIN_OPP, 100 * n_arm / opp, np.nan)
        ext = (x0 / 1e3, (x0 / 1e3) + n * CELL_KM, y0 / 1e3, (y0 / 1e3) + n * CELL_KM)
        tot_r, tot_a = 100 * n_ref.sum() / opp.sum(), 100 * n_arm.sum() / opp.sum()
        for ax, c, t in ((row[0], c_ref, f"{a.ref}: {tot_r:.1f}%"), (row[1], c_arm, f"{a.arm}: {tot_a:.1f}%")):
            im = ax.imshow(c, origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=100)
            ax.set_title(f"{aoi}  coverage, {t}  ({len(pairs)} pairs)")
        plt.colorbar(im, ax=row[1], fraction=0.046, label="% of pair-node opportunities with an estimate")
        d = c_arm - c_ref
        lim = max(5.0, float(np.nanpercentile(np.abs(d), 98)) if np.isfinite(d).any() else 5.0)
        im = row[2].imshow(d, origin="lower", extent=ext, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim))
        row[2].set_title(f"{a.arm} minus {a.ref}: {tot_a - tot_r:+.1f} pp (red = gain)")
        plt.colorbar(im, ax=row[2], fraction=0.046, label="percentage points")
        for ax, pid, what in ((row[3], best, "largest gain"), (row[4], worst, "largest loss")):
            example(ax, a, aoi, ref, arm, pid, what, ext)
        for ax in row:
            ax.set_aspect("equal"); ax.set_xlabel("x (km, EPSG:3413)")
        print(aoi, len(pairs), f"{tot_r:.1f} -> {tot_a:.1f}", best, flush=True)
    plt.tight_layout()
    plt.savefig(a.out, dpi=80)


if __name__ == "__main__":
    main()
