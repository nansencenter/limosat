"""M2 gate: pair-level differences between a reference run and test runs of the same pairs.
Per window-AOI and test arm: pairs in common, coverage (land excluded as step1_score.py) of each, and at nodes with an
estimate in both runs the vector difference |d_test - d_ref| (median, p90, p99, share > 500 m), plus the share of
nodes that have an estimate in exactly one run. A rerun of the reference itself gives the floor these are judged on.
Usage (limosat env): python pair_diff.py --windows jul,oct --ref fixmix_pf --arms fixmix_rt,fixmix_rt8,fixmix_pf_rerun
       [--aois R2-north-greenland-pack,P1-fram,P4-nansen-barents] [--json OUT]"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
sys.path.insert(0, str(EXP / "code"))
from step1_score import _land  # noqa: E402  (OSM land, >= 1 km inland)


def load(run):
    out = {}
    for m in sorted((EXP / "runs" / run / "work/pair-products/primary").glob("*.json")):
        meta = json.loads(m.read_text())
        d = np.load(m.with_suffix(".npz"))
        key = d["grid_row"].astype(np.int64) * 100000 + d["grid_column"]
        out[meta["pair_id"]] = (key, d["available"].astype(bool), d["displacement_m"].astype(np.float64),
                                d["source_xy_m"])
    return out


def compare(ref, test):
    pairs = sorted(set(ref) & set(test))
    diffs, cov_r, cov_t, one = [], [], [], 0
    nodes = 0
    for pid in pairs:
        kr, ar, dr, xy = ref[pid]
        kt, at, dt, _ = test[pid]
        common, ir, it = np.intersect1d(kr, kt, return_indices=True)
        sea = ~_land(xy[ir])
        a, b = ar[ir] & sea, at[it] & sea
        cov_r.append(a.sum() / max(sea.sum(), 1)); cov_t.append(b.sum() / max(sea.sum(), 1))
        both = a & b
        diffs.append(np.hypot(*(dt[it][both] - dr[ir][both]).T))
        one += int((a ^ b).sum()); nodes += int((a | b).sum())
    d = np.concatenate(diffs) if diffs else np.zeros(0)
    cr, ct = np.array(cov_r) * 100, np.array(cov_t) * 100
    rng = np.random.default_rng(0)
    boot = [rng.choice(ct - cr, len(cr)).mean() for _ in range(2000)] if len(cr) else [np.nan]
    return {"pairs": len(pairs), "cov_ref": float(cr.mean()) if len(cr) else None,
            "cov_test": float(ct.mean()) if len(ct) else None, "cov_diff_pp": float((ct - cr).mean()) if len(cr) else None,
            "cov_diff_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "nodes_both": int(d.size), "share_in_one_only": one / max(nodes, 1),
            "diff_median_m": float(np.median(d)) if d.size else None,
            "diff_p90_m": float(np.percentile(d, 90)) if d.size else None,
            "diff_p99_m": float(np.percentile(d, 99)) if d.size else None,
            "share_diff_gt_500m": float((d > 500).mean()) if d.size else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windows", default="jul,oct"); p.add_argument("--ref", default="fixmix_pf")
    p.add_argument("--arms", required=True)
    p.add_argument("--aois", default="R2-north-greenland-pack,P1-fram,P4-nansen-barents")
    p.add_argument("--json")
    a = p.parse_args()
    rows = []
    print(f"{'window':6s} {'aoi':24s} {'arm':16s} {'pairs':>5s} {'cov ref':>7s} {'test':>6s} {'diff pp':>7s} "
          f"{'95% CI':>15s} {'1-run only':>10s} {'|dd| med':>8s} {'p90':>6s} {'p99':>6s} {'>500m':>6s}")
    for w in a.windows.split(","):
        for aoi in a.aois.split(","):
            ref_run = f"{w}-{aoi}-{a.ref}"
            if not (EXP / "runs" / ref_run).exists():
                continue
            ref = load(ref_run)
            for arm in a.arms.split(","):
                run = f"{w}-{aoi}-{arm}"
                if not (EXP / "runs" / run / "logs/timing.txt").exists() or \
                        "compose" not in (EXP / "runs" / run / "logs/timing.txt").read_text():
                    continue
                r = {"window": w, "aoi": aoi, "arm": arm, **compare(ref, load(run))}
                rows.append(r)
                if not r["pairs"]:
                    continue
                print(f"{w:6s} {aoi:24s} {arm:16s} {r['pairs']:5d} {r['cov_ref']:6.1f}% {r['cov_test']:5.1f}% "
                      f"{r['cov_diff_pp']:+7.2f} [{r['cov_diff_ci'][0]:+5.2f},{r['cov_diff_ci'][1]:+5.2f}] "
                      f"{r['share_in_one_only'] * 100:9.1f}% {r['diff_median_m']:8.0f} {r['diff_p90_m']:6.0f} "
                      f"{r['diff_p99_m']:6.0f} {r['share_diff_gt_500m'] * 100:5.1f}%", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
