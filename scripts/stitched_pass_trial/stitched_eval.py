"""Stitched-pass trial, point evaluation (after both runs have matched): at given start points, sample the stitched
run's pair (source pass -> target pass) the way composition does (refield + sample_field) and record the endpoint,
the local evidence (nearest match, matches within 1/2 km, triangle spread) and the point-local consensus.
  siblings  SIB_CSV (sibling_features.py output): both links of a same-source sibling pair -> one stitched estimate;
  random    CENSUS_CSV (seam_census.py on random accepted links): stitched vs frame endpoint, by seam class;
  cases     the labelled cases (label/cases_chips.json) whose source and target fall in the window.
Usage: python stitched_eval.py NAME SIB_CSV CENSUS_CSV OUT_DIR [WORKERS]"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

B = "/cluster/work/projects/nn9878k/seachu/method-neutral-benchmark/efficientloftr-production"
_S = {}


def _load(run):
    from limosat.config import load_config
    from limosat.catalog import load_catalogue
    from limosat.planning import run_plan
    from limosat.pair_products import PairProductStore
    from limosat.pair_identity import SceneChecksums

    class Trusted(SceneChecksums):  # restaged scenes have fresh mtimes: trust the recorded digest
        def sha256(self, image):
            r = self._records.get(image.image_id)
            return r["sha256"] if r is not None else super().sha256(image)

    config = load_config(f"{B}/{run}/control/config.json")
    plan = run_plan(config, load_catalogue(config.catalogue, config.analysis_epsg))
    pairs = {it.pair.pair_id: it.pair for it in plan.pairs}
    return config, pairs, PairProductStore(config, Trusted(config.scene_checksums or None))


def _init(run):
    _S["config"], _S["pairs"], _S["store"] = _load(run)


def sample(args):
    pair_id, q = args
    from limosat.field import refield, sample_field, node_triangle_spread, estimate_points
    fc = _S["config"].field
    product = _S["store"].load(_S["pairs"][pair_id])
    if product is None:  # planned but never stored (counted in the summary as missing)
        return pair_id, {"s_missing_pair": np.ones(len(q))}
    field, matches = product.result.field, product.result.matches
    if fc.refield:
        field = refield(field, matches, fc)
    s = sample_field(field, q, fc.maximum_triangle_edge_m)
    out = dict(sx1=q[:, 0] + s.displacement_m[:, 0], sy1=q[:, 1] + s.displacement_m[:, 1], s_available=s.available,
               s_support_m=s.support_radius_m, s_residual_m=s.maximum_residual_m, s_spread_m=node_triangle_spread(field, q))
    if len(matches):
        tree = cKDTree(matches.source_xy_m)
        out["s_nearest_m"] = tree.query(q, k=1)[0]
        for r in (1000, 2000):
            out[f"s_n{r}"] = tree.query_ball_point(q, float(r), return_length=True)
        pe = estimate_points(matches, q, 12, 8, 3000.0, 500.0)
        d = np.asarray(pe["displacement_m"], float)
        out["s_pt_available"] = pe["available"]
        out["s_pt_x1"], out["s_pt_y1"] = q[:, 0] + d[:, 0], q[:, 1] + d[:, 1]
    return pair_id, {k: np.asarray(v, float) for k, v in out.items()}


def run_queries(df, run, workers):
    df = df.reset_index(drop=True)  # positions below index the whole frame (rows without a stitched pair included)
    groups = [(p, np.flatnonzero(df.spair.to_numpy() == p)) for p in df.spair.dropna().unique()]
    jobs = [(p, df[["x0", "y0"]].to_numpy()[idx]) for p, idx in groups]
    idx_of = dict(groups)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(run,)) as ex:
        for k, (p, out) in enumerate(ex.map(sample, jobs, chunksize=1)):
            for c, v in out.items():
                if c not in df:
                    df[c] = np.nan
                df.loc[df.index[idx_of[p]], c] = v
            if k % 100 == 0:
                print(k, "/", len(jobs), flush=True)
    return df


def main(name, sib_csv, census_csv, out, workers=16):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    _, fpairs, _ = _load(f"{name}-frames")
    _, spairs, _ = _load(f"{name}-stitched")
    cat = json.load(open(f"{B}/{name}-stitched/control/catalogue.json"))
    pass_of = {fr: f["properties"]["image_id"] for f in cat["features"] for fr in f["properties"]["frames"]}
    by_ids = {(p.source.image_id, p.target.image_id): pid for pid, p in spairs.items()}

    def spair(pid):
        p = fpairs.get(pid)
        return None if p is None else by_ids.get((pass_of.get(p.source.image_id), pass_of.get(p.target.image_id)))

    run = f"{name}-stitched"
    # 1. same-source siblings
    d = pd.read_csv(sib_csv)
    d["in_window"] = d.pair_id.isin(fpairs.keys())
    d = d[d.groupby("sib").in_window.transform("all")].copy()
    d["spair"] = [spair(p) for p in d.pair_id]
    print("siblings in window:", d.sib.nunique(), "with stitched pair:",
          int(d.groupby("sib").spair.apply(lambda s: s.notna().all()).sum()), flush=True)
    run_queries(d, run, workers).to_csv(out / "siblings.csv", index=False)
    # 2. random accepted links with their seam class
    r = pd.read_csv(census_csv)
    r = r[r.pair_id.isin(fpairs.keys())].copy()
    r["spair"] = [spair(p) for p in r.pair_id]
    print("random links in window:", len(r), "with stitched pair:", int(r.spair.notna().sum()), flush=True)
    run_queries(r, run, workers).to_csv(out / "random.csv", index=False)
    # 3. labelled cases
    fids = {(p.source.image_id, p.target.image_id): pid for pid, p in fpairs.items()}
    rows = []
    for c in json.load(open("label/cases_chips.json")):
        for side in ("A", "B"):
            fp = fids.get((c["source"]["scene"], c[side]["scene"]))
            if fp is not None:
                rows.append(dict(case=c["case"], side=side, pair_id=fp, x0=c["source"]["x"], y0=c["source"]["y"],
                                 x1=c[side]["x"], y1=c[side]["y"], ax=c["A"]["x"], ay=c["A"]["y"],
                                 bx=c["B"]["x"], by=c["B"]["y"], spair=spair(fp)))
    cdf = pd.DataFrame(rows)
    print("cases in window:", cdf.case.nunique() if len(cdf) else 0, flush=True)
    if len(cdf):
        run_queries(cdf, run, workers).to_csv(out / "cases.csv", index=False)
    print("done", name, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:5], *(int(x) for x in sys.argv[5:]))
