"""Shrink a finished run's pair products to what the scoring needs (Vega Home quota): every primary pair's npz is
rewritten without the per-match arrays (match_source_xy_m, match_target_xy_m, match_score, match_*_tile), which are
~95 % of the size, and gains 'match_cells' = matches per CELL_KM cell on the AOI grid (uint16, the input of
density.py). The KEEP_FULL pairs with the lowest pair-id hashes keep their matches for figures. The json sidecar is
marked 'compacted': true. Composition is already written; do not re-run compose on a compacted run.
Usage: python compact_run.py RUN_NAME [RUN_NAME ...]"""
import json, os, sys
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
CELL_KM, KEEP_FULL = 5.0, 3
MATCH_KEYS = ("match_source_xy_m", "match_target_xy_m", "match_score", "match_source_tile", "match_target_tile")


def aoi_edges(run):
    cases = json.loads((EXP / "code/cases.json").read_text())
    window, rest = run.split("-", 1)
    aoi = next(a for a in cases["aois"] if rest.startswith(a["id"] + "-"))
    (cx, cy), h = aoi["centre_km"], aoi["size_km"] / 2
    return (np.arange(cx - h, cx + h + 1e-6, CELL_KM) * 1e3, np.arange(cy - h, cy + h + 1e-6, CELL_KM) * 1e3)


def main(runs):
    for run in runs:
        ex, ey = aoi_edges(run)
        metas = sorted((EXP / "runs" / run / "work/pair-products/primary").glob("*.json"))
        keep = {m.name for m in metas[:KEEP_FULL]}
        before = after = 0
        for m in metas:
            meta = json.loads(m.read_text())
            data = m.with_suffix(".npz")
            if meta.get("compacted") or m.name in keep or not data.exists():
                continue
            before += data.stat().st_size
            z = dict(np.load(data))
            xy = z.get("match_source_xy_m", np.zeros((0, 2)))
            z["match_cells"] = np.histogram2d(xy[:, 0], xy[:, 1], [ex, ey])[0].T.astype(np.uint16)
            z["match_cells_edges_x"], z["match_cells_edges_y"] = ex, ey
            for k in MATCH_KEYS:
                z.pop(k, None)
            for k in ("source_xy_m", "displacement_m", "support_radius_m", "maximum_residual_m"):
                if k in z:
                    z[k] = z[k].astype(np.float32)
            tmp = data.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **z)
            os.replace(tmp, data)
            after += data.stat().st_size
            meta["compacted"] = True
            m.write_text(json.dumps(meta))
        print(f"{run}: {len(metas)} pairs, {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB ({len(keep)} kept full)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
