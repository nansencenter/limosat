"""Preprocessing experiment: pair displacement error at buoys, per arm, paired across arms.

Buoys come from the paper package (eloftr_paper.buoys: MOSAiC DN with the clock corrections, IABP Level 1 with the
ESSD deny list and track screening; interpolation at most 3 h from a fix, fixes at most 6 h apart). An event is one
(pair, buoy): the buoy's position at the source and target times, inside the AOI, and the pair's field node nearest
to the buoy's source position (within 2 km; nodes are 4 km apart). Error = |buoy displacement - node displacement|.
'common' rows use only events where every arm has an estimate at that node, so arms are compared on identical events.
Usage (rank5 env, ELOFTR_PAPER_MACHINE=vega, PYTHONPATH incl. $EXP/paper/src):
  python buoy_eval.py WINDOW AOI      Writes $EXP/scores/<window>-<aoi>-buoys.json"""
import argparse, json, os
from pathlib import Path

import numpy as np
import pandas as pd

from eloftr_paper import buoys

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
ARMS = os.environ.get("ARMS", "vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia,hhhv_snr,hh_ia_ml").split(",")
MAX_NODE_M = 2000.0


def seconds(text):
    return int(pd.Timestamp(text).value // 10**9)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi")
    a = p.parse_args()
    cases = json.loads((EXP / "code/cases.json").read_text())
    aoi = next(x for x in cases["aois"] if x["id"] == a.aoi)
    (cx, cy), h = aoi["centre_km"], aoi["size_km"] / 2
    x0, y0, x1, y1 = 1e3 * (cx - h), 1e3 * (cy - h), 1e3 * (cx + h), 1e3 * (cy + h)
    start, stop = cases["windows"][a.window]
    tracks = buoys.load(start, stop)
    ids = list(tracks)
    keep = ~buoys.denied(ids)
    tracks = {k: tracks[k] for k, ok in zip(ids, keep) if ok}
    arms = [arm for arm in ARMS if (EXP / "runs" / f"{a.window}-{a.aoi}-{arm}").exists()]
    events = {}   # (pair_id, buoy) -> {arm: error or nan}
    for arm in arms:
        for meta_path in sorted((EXP / "runs" / f"{a.window}-{a.aoi}-{arm}" / "work/pair-products/primary").glob("*.json")):
            meta = json.loads(meta_path.read_text())
            ts, tt = seconds(meta["source_time_utc"]), seconds(meta["target_time_utc"])
            z = np.load(meta_path.with_suffix(".npz"))
            sxy, ok, d = z["source_xy_m"], z["available"], z["displacement_m"]
            for bid, (track, _platform) in tracks.items():
                bx, by, _ = buoys.interpolate(track, np.array([ts, tt]))
                if not np.all(np.isfinite(bx)) or not (x0 <= bx[0] <= x1 and y0 <= by[0] <= y1):
                    continue
                dist = np.hypot(sxy[:, 0] - bx[0], sxy[:, 1] - by[0])
                k = int(np.argmin(dist)) if dist.size else -1
                key = (meta["pair_id"], bid)
                err = np.nan
                if k >= 0 and dist[k] <= MAX_NODE_M and ok[k]:
                    err = float(np.hypot(bx[1] - bx[0] - d[k, 0], by[1] - by[0] - d[k, 1]))
                events.setdefault(key, {})[arm] = err
    table = pd.DataFrame.from_dict(events, orient="index").reindex(columns=arms)
    common = table.dropna()
    rows = {}
    for arm in arms:
        own = table[arm].dropna()
        rows[arm] = {"events": int(own.size), "median_m": float(own.median()) if own.size else None,
                     "p90_m": float(own.quantile(0.9)) if own.size else None,
                     "common_events": int(common.shape[0]),
                     "common_median_m": float(common[arm].median()) if len(common) else None,
                     "common_p90_m": float(common[arm].quantile(0.9)) if len(common) else None,
                     "common_rmse_m": float(np.sqrt((common[arm] ** 2).mean())) if len(common) else None}
    out = EXP / "scores"; out.mkdir(exist_ok=True)
    (out / f"{a.window}-{a.aoi}-buoys.json").write_text(json.dumps({"buoys_in_window": len(tracks),
        "events_any": int(table.shape[0]), "rows": rows}, indent=1))
    n_buoys = len({b for _, b in common.index}) if len(common) else 0
    print(f"{a.window} {a.aoi}: {table.shape[0]} pair-buoy events with a buoy in the AOI, {len(common)} where every "
          f"arm has an estimate ({n_buoys} buoys)")
    print(f"{'arm':15s} {'events':>6s} {'med m':>6s} {'p90 m':>6s} | {'common med':>10s} {'p90':>6s} {'rmse':>6s}")
    for arm, r in rows.items():
        f = lambda v: f"{v:6.0f}" if v is not None else "     -"
        print(f"{arm:15s} {r['events']:6d} {f(r['median_m'])} {f(r['p90_m'])} | {f(r['common_median_m']):>10s} "
              f"{f(r['common_p90_m'])} {f(r['common_rmse_m'])}")


if __name__ == "__main__":
    main()
