"""S1 check: do the high-HV-weight settings gain coverage from static (zero-motion) matches on HV noise patterns?

For each T3 setting (forward runs), over pairs whose consensus drift (median |d| of ref_vae, ref_hh_ia, fus_D nodes) is
> 1 km:
  zero%    share of available nodes with |displacement| < 150 m (static-pattern signature over moving ice)
  extra    nodes available in this setting but not in ref_vae
  x_zero%  zero% among the extra nodes
  x_dev50/90  |displacement - median of available 3x3 grid neighbours (same field)| for the extra nodes, m
  dev50    same neighbour deviation over all available nodes, m
Per-AOI lines for the settings named in --focus.
Usage: python t3_motion_check.py [--focus fus_D,fus_nogate,...]"""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
WINDOW = os.environ.get("T3_WINDOW", "aug")
T3 = EXP / ("t3" if WINDOW == "aug" else f"t3_{WINDOW}")
ZERO_M, MOVING_M = 150.0, 1000.0


def load(setting, key):
    f = T3 / "results" / setting / f"{key}_fw.npz"
    return dict(np.load(f)) if f.exists() else None


def neighbour_dev(d):
    rows, cols, disp, av = d["grid_row"], d["grid_column"], d["displacement_m"], d["available"]
    grid = {}
    for i in np.flatnonzero(av):
        grid[(rows[i], cols[i])] = disp[i]
    out = np.full(av.size, np.nan)
    for i in np.flatnonzero(av):
        nb = [grid[(rows[i] + a, cols[i] + b)] for a in (-1, 0, 1) for b in (-1, 0, 1)
              if (a or b) and (rows[i] + a, cols[i] + b) in grid]
        if len(nb) >= 3:
            out[i] = np.linalg.norm(disp[i] - np.median(nb, axis=0))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--focus", default="ref_vae,ref_hhhv_snr,fus_D,fus_nogate,fus_nogate_gauss1_tile160,"
                                      "fus_nogate_hv07_gauss1,fus_nogate_hv10")
    a = p.parse_args()
    pairs = json.loads((T3 / "pairs.json").read_text())
    keys = [hashlib.sha1(r["pair_id"].encode()).hexdigest()[:12] for r in pairs]
    aois = [r.get("aoi", "?") for r in pairs]
    settings = sorted(d.name for d in (T3 / "results").iterdir() if d.is_dir())
    moving = []
    for k in keys:
        mags = []
        for s in ("ref_vae", "ref_hh_ia", "fus_D"):
            d = load(s, k)
            if d is not None and d["available"].any():
                mags.append(np.linalg.norm(d["displacement_m"][d["available"]], axis=1))
        moving.append(bool(mags) and float(np.median(np.concatenate(mags))) > MOVING_M)
    print(f"{sum(moving)} of {len(keys)} pairs with consensus drift > {MOVING_M:.0f} m")
    print(f"{'setting':28s} {'nodes':>7s} {'zero%':>6s} {'extra':>6s} {'x_zero%':>7s} {'x_dev50':>7s} {'x_dev90':>7s} {'dev50':>6s}")
    focus = a.focus.split(",")
    per_aoi = {}
    for s in settings:
        n = z = ex = exz = 0
        xdev, dev = [], []
        for k, mv, aoi in zip(keys, moving, aois):
            if not mv:
                continue
            d, r = load(s, k), load("ref_vae", k)
            if d is None or r is None:
                continue
            av = d["available"]
            mag = np.linalg.norm(d["displacement_m"], axis=1)
            nd = neighbour_dev(d)
            extra = av & ~r["available"]
            n += int(av.sum()); z += int((av & (mag < ZERO_M)).sum())
            ex += int(extra.sum()); exz += int((extra & (mag < ZERO_M)).sum())
            xdev.append(nd[extra]); dev.append(nd[av])
            if s in focus:
                t = per_aoi.setdefault((s, aoi), [0, 0, 0, 0])
                t[0] += int(av.sum()); t[1] += int((av & (mag < ZERO_M)).sum())
                t[2] += int(extra.sum()); t[3] += int((extra & (mag < ZERO_M)).sum())
        xd = np.concatenate(xdev) if xdev else np.array([np.nan]); xd = xd[np.isfinite(xd)]
        dv = np.concatenate(dev) if dev else np.array([np.nan]); dv = dv[np.isfinite(dv)]
        pc = lambda v, q: float(np.percentile(v, q)) if v.size else np.nan
        print(f"{s:28s} {n:7d} {100 * z / max(n, 1):6.2f} {ex:6d} {100 * exz / max(ex, 1):7.2f} "
              f"{pc(xd, 50):7.0f} {pc(xd, 90):7.0f} {pc(dv, 50):6.0f}")
    print("\nper AOI (moving pairs): nodes, zero%, extra, extra zero%")
    for (s, aoi), (n, z, ex, exz) in sorted(per_aoi.items(), key=lambda t: (t[0][1], t[0][0])):
        print(f"  {aoi:26s} {s:28s} {n:6d} {100 * z / max(n, 1):6.2f} {ex:6d} {100 * exz / max(ex, 1):6.2f}")


if __name__ == "__main__":
    main()
