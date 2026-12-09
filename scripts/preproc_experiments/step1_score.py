"""Step 1 table: per window and AOI, coverage of the reference and the test arm (share of field nodes with an estimate,
mean over pairs), paired difference with 95 % bootstrap CI over pairs, share of pairs where the test arm is better.
Second block (--coherent): the same for neighbour-coherent coverage, counting only estimates that agree with the median
of their own arm's estimates at the 8 neighbouring grid nodes (>= 3 neighbours, within max(500 m, 25 % of that median)).
Isolated or inconsistent estimates (seen in the marginal ice zone for both inputs) then do not count as gains.
Land nodes (>= 1 km inland, OSM raster) are excluded from both measures (9 Dec).
Usage (rank5 env): python step1_score.py [--ref vae] [--arm fixmix_pf] [--windows aug,jun,...] [--coherent]"""
import argparse, json, os
from pathlib import Path

import numpy as np

LAND = None


def _land(xy):
    global LAND
    if LAND is None:
        L = np.load("/Data/sat/seachu/auxdata/land_osm_3413_1km.npz")
        LAND = (L["inland_km"], float(L["x0"]), float(L["y1"]), float(L["res"]))
    ik, x0, y1, res = LAND
    c = ((xy[:, 0] - x0) / res).astype(int); r = ((y1 - xy[:, 1]) / res).astype(int)
    return ik[r, c] >= 1.0


def coverage(run):
    """Share of field nodes with an estimate per pair; land nodes (>= 1 km inland, OSM) excluded."""
    out = {}
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        d = np.load(m.with_suffix(".npz"))
        sea = ~_land(d["source_xy_m"])
        out[json.loads(m.read_text())["pair_id"]] = float(d["available"][sea].mean()) if sea.any() else 0.0
    return out

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
MIN_NEIGHBOURS, ABS_M, REL = 3, 500.0, 0.25


def coherent_share(npz):
    d = np.load(npz)
    ok, r, c, dp = d["available"], d["grid_row"], d["grid_column"], d["displacement_m"]
    if not ok.any():
        return 0.0
    r0, c0 = r.min(), c.min()
    grid = np.full((r.max() - r0 + 3, c.max() - c0 + 3, 2), np.nan)
    rr, cc = r - r0 + 1, c - c0 + 1
    grid[rr[ok], cc[ok]] = dp[ok]
    neigh = np.stack([grid[rr + i, cc + j] for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j], axis=1)  # (n, 8, 2)
    count = np.isfinite(neigh[..., 0]).sum(1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(neigh, axis=1)
    err = np.hypot(*(dp - med).T)
    tol = np.maximum(ABS_M, REL * np.hypot(*med.T))
    good = ok & (count >= MIN_NEIGHBOURS) & (err <= tol)
    sea = ~_land(d["source_xy_m"])
    return float(good[sea].mean()) if sea.any() else 0.0


def coherent(run):
    out = {}
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        out[json.loads(m.read_text())["pair_id"]] = coherent_share(m.with_suffix(".npz"))
    return out


_SIC = {}


def _sic_nodes(npz, meta):
    """ASI concentration at the field nodes (source day), cached per pair (same grid for every arm)."""
    key = meta["pair_id"]
    if key not in _SIC:
        from datetime import datetime
        from limosat.surface import AsiConcentration
        global _ASI
        if "_ASI" not in globals():
            _ASI = AsiConcentration((("/Data/sat/seachu/auxdata/bremen_asi_amsr2/n3125/v5.4", "n3125"),))
        xy = np.load(npz)["source_xy_m"]
        day = datetime.strptime(meta["source_image_id"].split("_")[4][:8], "%Y%m%d")
        _SIC[key] = _ASI.sample(xy[:, 0], xy[:, 1], day)
    return _SIC[key]


def by_sic(lo, hi):
    """Share of sea nodes with ASI in [lo, hi] % that have an estimate; pairs without such nodes are skipped."""
    def measure(run):
        out = {}
        for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
            meta = json.loads(m.read_text()); npz = m.with_suffix(".npz")
            d = np.load(npz)
            sic = _sic_nodes(npz, meta)
            sel = ~_land(d["source_xy_m"]) & (sic >= lo) & (sic <= hi)
            if sel.sum() >= 20:
                out[meta["pair_id"]] = float(d["available"][sel].mean())
        return out
    return measure


def table(a, measure, label, rng):
    print(f"\n{label}")
    print(f"{'window':6s} {'aoi':24s} {'pairs':>5s} {a.ref:>9s} {a.arm:>10s} {'diff pp':>7s} {'95% CI':>16s} {'better':>6s}")
    for w in a.windows.split(","):
        for run in sorted((EXP / "runs").glob(f"{w}-*-{a.arm}")):
            aoi = run.name[len(w) + 1:-len(a.arm) - 1]
            ref_run = EXP / "runs" / f"{w}-{aoi}-{a.ref}"
            if not ref_run.exists() or not (run / "logs/timing.txt").exists():
                continue
            if "compose" not in (run / "logs/timing.txt").read_text():
                continue
            cov, ref = measure(run.name), measure(ref_run.name)
            common = sorted(set(cov) & set(ref))
            if not common:
                continue
            x, r = np.array([cov[k] for k in common]) * 100, np.array([ref[k] for k in common]) * 100
            d = x - r
            boot = [rng.choice(d, d.size).mean() for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{w:6s} {aoi:24s} {d.size:5d} {r.mean():8.1f}% {x.mean():9.1f}% {d.mean():+7.2f} "
                  f"[{lo:+6.2f}, {hi:+6.2f}] {np.mean(d > 0) * 100:5.0f}%", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="vae"); p.add_argument("--arm", default="fixmix_pf")
    p.add_argument("--windows", default="jan,jun,jul,aug,sep,oct")
    p.add_argument("--coherent", action="store_true")
    p.add_argument("--sic", action="store_true", help="split by AMSR2 ASI: ice (>= 50 %%), MIZ (15-50 %%), water (<= 5 %%)")
    a = p.parse_args()
    rng = np.random.default_rng(0)
    table(a, coverage, "coverage (all estimates; land nodes excluded)", rng)
    if a.coherent:
        table(a, coherent, "neighbour-coherent coverage (land nodes excluded)", rng)
    if a.sic:
        table(a, by_sic(50, 100), "coverage on ice (ASI >= 50 %)", rng)
        table(a, by_sic(15, 50), "coverage in the marginal zone (ASI 15-50 %)", rng)
        table(a, by_sic(0, 5), "estimates on open water (ASI <= 5 %; should stay near 0)", rng)


if __name__ == "__main__":
    main()
