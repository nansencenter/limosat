"""Step 1 table: per window and AOI, coverage of the reference and the test arm (share of field nodes with an estimate,
mean over pairs), paired difference with 95 % bootstrap CI over pairs, share of pairs where the test arm is better.
Usage (rank5 env): python step1_score.py [--ref vae] [--arm fixmix_pf] [--windows aug,jun,...]"""
import argparse, os
from pathlib import Path

import numpy as np

from paired_ci import coverage

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="vae"); p.add_argument("--arm", default="fixmix_pf")
    p.add_argument("--windows", default="jan,jun,jul,aug,sep,oct")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    print(f"{'window':6s} {'aoi':24s} {'pairs':>5s} {a.ref:>9s} {a.arm:>10s} {'diff pp':>7s} {'95% CI':>16s} {'better':>6s}")
    for w in a.windows.split(","):
        for run in sorted((EXP / "runs").glob(f"{w}-*-{a.arm}")):
            aoi = run.name[len(w) + 1:-len(a.arm) - 1]
            ref_run = EXP / "runs" / f"{w}-{aoi}-{a.ref}"
            if not ref_run.exists():
                continue
            cov, ref = coverage(run.name), coverage(ref_run.name)
            common = sorted(set(cov) & set(ref))
            if not common:
                continue
            x, r = np.array([cov[k] for k in common]) * 100, np.array([ref[k] for k in common]) * 100
            d = x - r
            boot = [rng.choice(d, d.size).mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{w:6s} {aoi:24s} {d.size:5d} {r.mean():8.1f}% {x.mean():9.1f}% {d.mean():+7.2f} "
                  f"[{lo:+6.2f}, {hi:+6.2f}] {np.mean(d > 0) * 100:5.0f}%", flush=True)


if __name__ == "__main__":
    main()
