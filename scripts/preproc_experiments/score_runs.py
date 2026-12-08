"""Preprocessing experiment, step 4 (CPU): compare the arms of one AOI-window from their primary pair products.

Every arm has the same catalogue, so the same planned pairs and the same field-grid nodes; comparisons are paired on
(pair, node). Per arm:
  pairs          primary pair products written
  matches/pair   median matcher matches kept per pair
  coverage       share of field nodes with an estimate ('available'), pooled over all pairs
  gain vs vae    coverage minus the vae arm's coverage on the same nodes (percentage points)
  dev p50/p90    distance (m) from the across-arm median displacement, on nodes where >= 3 arms have an estimate:
                 a buoy-free consistency score (lower = closer to the consensus)
  only-arm       nodes where this arm has an estimate and vae has none (share of all nodes)
Usage (rank5 env): python score_runs.py WINDOW AOI [--arms a,b,...]   Writes $EXP/scores/<window>-<aoi>.json"""
import argparse, json, os
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
ARMS = "vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia,hhhv_snr,hh_ia_ml"


def load(run):
    pairs = {}
    for meta_path in sorted((EXP / "runs" / run / "work/pair-products/primary").glob("*.json")):
        meta = json.loads(meta_path.read_text())
        z = np.load(meta_path.with_suffix(".npz"))
        nodes = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(z["grid_row"], z["grid_column"]))}
        pairs[meta["pair_id"]] = {"matches": int(meta["match_count"]), "nodes": nodes,
                                  "available": z["available"].copy(), "d": z["displacement_m"].copy(),
                                  "seconds": meta["runtime_seconds"]["total"]}
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("--arms", default=ARMS)
    a = p.parse_args()
    arms = [arm for arm in a.arms.split(",") if (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}").exists()]
    data = {arm: load(f"{a.window}-{a.aoi}-{arm}") for arm in arms}
    common = sorted(set.intersection(*(set(d) for d in data.values())))
    # node table over common pairs: union of node keys per pair
    avail = {arm: [] for arm in arms}; disp = {arm: [] for arm in arms}
    for pid in common:
        keys = sorted(set().union(*(data[arm][pid]["nodes"] for arm in arms)))
        for arm in arms:
            rec = data[arm][pid]; idx = [rec["nodes"].get(k, -1) for k in keys]
            ok = np.array([i >= 0 and bool(rec["available"][i]) for i in idx])
            d = np.full((len(keys), 2), np.nan)
            d[ok] = rec["d"][[i for i, o in zip(idx, ok) if o]]
            avail[arm].append(ok); disp[arm].append(d)
    A = {arm: np.concatenate(v) if v else np.zeros(0, bool) for arm, v in avail.items()}
    D = {arm: np.concatenate(v) if v else np.zeros((0, 2)) for arm, v in disp.items()}
    stack = np.stack([D[arm] for arm in arms])             # arms x nodes x 2
    count = np.isfinite(stack[..., 0]).sum(0)
    consensus = np.nanmedian(stack, axis=0) if len(arms) else None
    multi = count >= 3
    rows = {}
    base = A.get("vae")
    for arm in arms:
        dev = np.linalg.norm(D[arm][multi] - consensus[multi], axis=1)
        dev = dev[np.isfinite(dev)]
        matches = [data[arm][pid]["matches"] for pid in common]
        rows[arm] = {"pairs": len(data[arm]), "common_pairs": len(common),
                     "matches_per_pair_median": float(np.median(matches)) if matches else 0.0,
                     "matches_total": int(np.sum(matches)),
                     "coverage": float(A[arm].mean()) if A[arm].size else 0.0,
                     "gain_vs_vae_pts": float(100 * (A[arm].mean() - base.mean())) if base is not None and A[arm].size else 0.0,
                     "only_this_arm_vs_vae": float((A[arm] & ~base).mean()) if base is not None and A[arm].size else 0.0,
                     "dev_p50_m": float(np.percentile(dev, 50)) if dev.size else float("nan"),
                     "dev_p90_m": float(np.percentile(dev, 90)) if dev.size else float("nan"),
                     "dev_nodes": int(dev.size),
                     "seconds_per_pair": float(np.mean([data[arm][pid]["seconds"] for pid in common])) if common else 0.0}
    out = EXP / "scores"; out.mkdir(exist_ok=True)
    (out / f"{a.window}-{a.aoi}.json").write_text(json.dumps({"nodes": int(A[arms[0]].size), "rows": rows}, indent=1))
    print(f"{a.window} {a.aoi}: {len(common)} common pairs, {A[arms[0]].size} pair-nodes, "
          f"{int(multi.sum())} with >= 3 arms")
    print(f"{'arm':15s} {'pairs':>5s} {'match/pr':>8s} {'cover%':>7s} {'vs vae':>7s} {'only%':>6s} {'dev50 m':>8s} {'dev90 m':>8s}")
    for arm, r in rows.items():
        print(f"{arm:15s} {r['pairs']:5d} {r['matches_per_pair_median']:8.0f} {100 * r['coverage']:7.1f} "
              f"{r['gain_vs_vae_pts']:+7.1f} {100 * r['only_this_arm_vs_vae']:6.1f} {r['dev_p50_m']:8.0f} {r['dev_p90_m']:8.0f}")


if __name__ == "__main__":
    main()
