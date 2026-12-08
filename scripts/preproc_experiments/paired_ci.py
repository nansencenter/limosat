"""Noise floor for arm-vs-reference coverage: per-pair coverage (share of field nodes with an estimate), paired
difference to the reference arm, 95 % bootstrap interval over pairs (pairs resampled, 2000 draws).
Usage (rank5 env): python paired_ci.py WINDOW AOI [--ref vae] [--arms a,b,...]"""
import argparse, json, os
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))


def coverage(run):
    out = {}
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        meta = json.loads(m.read_text())
        out[meta["pair_id"]] = float(np.load(m.with_suffix(".npz"))["available"].mean())
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument("window"); p.add_argument("aoi")
    p.add_argument("--ref", default="vae"); p.add_argument("--arms", default=os.environ.get("ARMS", ""))
    a = p.parse_args()
    arms = [x for x in a.arms.split(",") if x and x != a.ref]
    ref = coverage(f"{a.window}-{a.aoi}-{a.ref}")
    rng = np.random.default_rng(0)
    print(f"{a.window} {a.aoi}: coverage difference to {a.ref}, percentage points (mean over pairs, 95% bootstrap CI)")
    for arm in arms:
        cov = coverage(f"{a.window}-{a.aoi}-{arm}")
        common = sorted(set(cov) & set(ref))
        d = 100 * np.array([cov[k] - ref[k] for k in common])
        boot = [rng.choice(d, d.size).mean() for _ in range(2000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"{arm:15s} n={d.size:4d} {d.mean():+6.2f} [{lo:+6.2f}, {hi:+6.2f}]  better in {np.mean(d > 0) * 100:3.0f}% of pairs")


if __name__ == "__main__":
    main()
