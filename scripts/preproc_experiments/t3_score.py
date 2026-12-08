"""T3 scoring: one row per setting from $EXP/t3/results (made by t3_sweep.py run).

coverage   mean over pairs of the forward field's available-node share (same node grid for every setting)
vs D       paired difference to the base's default setting (hh_D or fus_D; ref_* against hh_D), percentage points,
           mean over pairs with a 95 % bootstrap CI
thin/empty 5 km cells with < half / zero of the median-over-settings match count (same base; cells where that median
           is >= 5), pooled over forward pairs
fb50/fb90  forward-backward round trip of the fields, metres: forward node x -> x + d_f, reverse displacement d_b
           interpolated there (linear, only within 6 km of a reverse available node); error |d_f + d_b|.
           Needs no buoys; low error = the two directions agree
fb_cov     share of forward nodes that are available and round-trip within FB_OK_M (coverage that both directions
           confirm)
Usage: python t3_score.py [--csv OUT]"""
import argparse, json, os
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
WINDOW = os.environ.get("T3_WINDOW", "aug")
T3 = EXP / ("t3" if WINDOW == "aug" else f"t3_{WINDOW}")
FB_OK_M, NEAR_M, MIN_REF, BOOT = 500.0, 6000.0, 5, 2000


def fb_errors(fw, bw):
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    a = fw["available"]
    x, d = fw["source_xy_m"][a].astype(float), fw["displacement_m"][a].astype(float)
    err = np.full(a.size, np.nan)
    b = bw["available"]
    if a.sum() == 0 or b.sum() < 3:
        return err
    bx, bd = bw["source_xy_m"][b].astype(float), bw["displacement_m"][b].astype(float)
    y = x + d
    try:
        db = LinearNDInterpolator(bx, bd)(y)
    except Exception:  # degenerate reverse support (collinear nodes)
        return err
    near = cKDTree(bx).query(y)[0] <= NEAR_M
    e = np.linalg.norm(d + db, axis=1)
    e[~near] = np.nan
    err[np.flatnonzero(a)] = e
    return err


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv")
    p.add_argument("--vs", help="compare every setting to this one (e.g. ref_vae) instead of its base default")
    args = p.parse_args()
    pairs = json.loads((T3 / "pairs.json").read_text())
    import hashlib
    keys = [hashlib.sha1(r["pair_id"].encode()).hexdigest()[:12] for r in pairs]
    settings = sorted(d.name for d in (T3 / "results").iterdir() if d.is_dir())
    data = {}
    for s in settings:
        rows = []
        for k in keys:
            f, b = T3 / "results" / s / f"{k}_fw.npz", T3 / "results" / s / f"{k}_bw.npz"
            if not f.exists():
                rows.append(None); continue
            fw = dict(np.load(f)); bw = dict(np.load(b)) if b.exists() else None
            err = fb_errors(fw, bw) if bw is not None else np.full(fw["available"].size, np.nan)
            rows.append(dict(cov=fw["available"].mean() if fw["available"].size else 0.0, n=int(fw["match_count"]),
                             cells=fw["match_cells"].astype(float), err=err, avail=fw["available"],
                             bw_cov=bw["available"].mean() if bw is not None and bw["available"].size else np.nan,
                             sec=float(fw["seconds"]) + (float(bw["seconds"]) if bw is not None else 0.0)))
        data[s] = rows
    base_of = lambda s: "fus" if s.startswith("fus") or s == "ref_hhhv_snr" else "hh"
    medians = {}
    for base in ("hh", "fus"):
        group = [s for s in settings if base_of(s) == base]
        medians[base] = [np.median([data[s][i]["cells"] for s in group if data[s][i] is not None], axis=0)
                         if any(data[s][i] is not None for s in group) else None for i in range(len(keys))]
    rng = np.random.default_rng(0)
    print(f"{len(pairs)} pairs (fw + bw); thin/empty against the median over settings of the same base")
    hdr = f"{'setting':20s} {'n':>3s} {'cover%':>7s} {'vs D':>6s} {'95% CI':>16s} {'bw%':>6s} {'match/pr':>8s} " \
          f"{'thin%':>6s} {'empty%':>6s} {'fb50':>6s} {'fb90':>6s} {'fb_cov%':>7s} {'s/pair':>6s}"
    print(hdr)
    out = []
    for s in settings:
        rows = data[s]
        ok = [i for i, r in enumerate(rows) if r is not None]
        if not ok:
            continue
        ref = "fus_D" if base_of(s) == "fus" and s != "ref_hh_ia" else "hh_D"
        ref = "hh_D" if s == "ref_hh_ia" else ref
        ref = args.vs or ref
        diffs = [100 * (rows[i]["cov"] - data[ref][i]["cov"]) for i in ok if ref in data and data[ref][i] is not None]
        diffs = np.array(diffs)
        if diffs.size:
            boot = rng.choice(diffs, (BOOT, diffs.size)).mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5]); dm = diffs.mean()
        else:
            lo = hi = dm = np.nan
        thin = empty = tot = 0
        for i in ok:
            m = medians[base_of(s)][i]
            if m is None:
                continue
            sel = m >= MIN_REF
            c = rows[i]["cells"][sel]
            thin += int((c < 0.5 * m[sel]).sum()); empty += int((c == 0).sum()); tot += int(sel.sum())
        err = np.concatenate([rows[i]["err"] for i in ok])
        avail = np.concatenate([rows[i]["avail"] for i in ok])
        fin = err[np.isfinite(err)]
        fb_cov = 100 * np.mean(np.nan_to_num(err, nan=np.inf) <= FB_OK_M) if err.size else np.nan
        row = dict(setting=s, pairs=len(ok), cover=100 * np.mean([rows[i]["cov"] for i in ok]), vs_D=dm, ci_lo=lo,
                   ci_hi=hi, bw_cover=100 * np.nanmean([rows[i]["bw_cov"] for i in ok]),
                   matches=float(np.median([rows[i]["n"] for i in ok])),
                   thin=100 * thin / max(tot, 1), empty=100 * empty / max(tot, 1),
                   fb50=float(np.median(fin)) if fin.size else np.nan,
                   fb90=float(np.percentile(fin, 90)) if fin.size else np.nan, fb_cov=fb_cov,
                   sec=float(np.mean([rows[i]["sec"] for i in ok]) / 2))
        out.append(row)
        print(f"{s:20s} {row['pairs']:3d} {row['cover']:7.1f} {dm:+6.2f} [{lo:+6.2f},{hi:+6.2f}] {row['bw_cover']:6.1f} "
              f"{row['matches']:8.0f} {row['thin']:6.2f} {row['empty']:6.2f} {row['fb50']:6.0f} {row['fb90']:6.0f} "
              f"{row['fb_cov']:7.1f} {row['sec']:6.1f}")
    if args.csv:
        import csv
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)


if __name__ == "__main__":
    main()
