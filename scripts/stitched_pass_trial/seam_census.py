"""Seam census: for each sampled link, how far is its target endpoint from the edge of its own target frame, and from
the edge of the whole pass (target frame + the other frames of the same acquisition pass), and from the nearest
valid pixel of another frame of the pass (d_other_frame)?
  d_frame - distance to the nearest invalid/outside pixel of the target frame
  d_pass  - the same for the union of all frames of the pass
A link near a seam has a small d_frame but a large d_pass (an adjacent frame continues the image); near an outer edge
or coast both are small; interior links have a large d_frame.
Distances by rings of 24 points at 0.25 ... 6 km (resolution = ring spacing).
Usage: python seam_census.py IN_CSV OUT_CSV KIND   (KIND: links -> columns pair_id,x1,y1 ; buoys -> pair_id,x,y,base_dx,base_dy)"""
import glob, os, re, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

RADII = np.array([250, 500, 750, 1000, 1500, 2000, 3000, 4000, 6000.0])
ANG = np.linspace(0, 2 * np.pi, 24, endpoint=False)
RING = np.stack([np.c_[r * np.cos(ANG), r * np.sin(ANG)] for r in RADII])  # (R, 24, 2)
ID = re.compile(r"(S1[ABC])_EW_GRD._1S.._(\d{8}T\d{6})_\d{8}T\d{6}_(\d{6})_")
W = "/cluster/work/projects/nn9878k/seachu/limosat_staging"
INDEX = {os.path.basename(p)[:-5]: p for p in glob.glob(f"{W}/*/s1_preprocessed/20*/*/*.tiff")}
PASSES = {}
for sid in INDEX:
    m = ID.match(sid)
    if m: PASSES.setdefault((m.group(1), m.group(3)), []).append(sid)


def pass_key(sid):
    m = ID.match(sid); return (m.group(1), m.group(3)) if m else None


def first_invalid(valid):  # valid (R, 24) -> distance of the first ring with an invalid point
    bad = ~valid.all(axis=1)
    return float(RADII[np.argmax(bad)]) if bad.any() else np.inf


def work(args):
    from limosat.imagery import _cached_target_validity
    target, xy = args
    out = np.full((len(xy), 4), np.nan)
    if target not in INDEX: return target, out
    siblings = [s for s in PASSES.get(pass_key(target), []) if s != target]
    vt = _cached_target_validity(INDEX[target], 3413, 3)
    vs = [_cached_target_validity(INDEX[s], 3413, 3) for s in siblings]
    for i, p in enumerate(xy):
        pts = (p + RING).reshape(-1, 2)
        a = np.asarray(vt(pts), bool)
        o = np.zeros_like(a)
        for v in vs:
            miss = ~o
            if miss.any(): o[miss] = np.asarray(v(pts[miss]), bool)
        u = a | o
        other = o.reshape(len(RADII), -1).any(axis=1)  # another frame of the pass has valid pixels on this ring
        d_other = float(RADII[np.argmax(other)]) if other.any() else np.inf
        out[i] = first_invalid(a.reshape(len(RADII), -1)), first_invalid(u.reshape(len(RADII), -1)), len(siblings), d_other
    return target, out


if __name__ == "__main__":
    src, dst, kind = sys.argv[1:4]
    d = pd.read_csv(src)
    if kind == "buoys":
        d["x1"], d["y1"] = d.x + d.base_dx, d.y + d.base_dy
    d["target"] = d.pair_id.str.split("__").str[1]
    d["d_frame_m"] = np.nan; d["d_pass_m"] = np.nan; d["pass_frames"] = np.nan; d["d_other_frame_m"] = np.nan
    groups = list(d.groupby("target").indices.items())
    jobs = [(t, d[["x1", "y1"]].to_numpy()[idx]) for t, idx in groups]
    lookup = dict(groups)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 24))) as ex:
        for k, (t, out) in enumerate(ex.map(work, jobs, chunksize=2)):
            idx = lookup[t]
            d.loc[d.index[idx], ["d_frame_m", "d_pass_m", "pass_frames", "d_other_frame_m"]] = out
            if k % 200 == 0: print(k, "/", len(jobs), flush=True)
    d.to_csv(dst, index=False)
    print("done", dst, "missing targets", int(d.d_frame_m.isna().sum()), flush=True)
