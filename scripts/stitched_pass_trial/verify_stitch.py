"""Check one stitched pass: the pipeline's 512-px tiles at 80 m, sampled from the stitched image, must equal the same
tiles sampled from each frame wherever the frame is valid (and where the frame was first in the overlap order).
Usage: python verify_stitch.py RUN_DIR [N_PASSES]"""
import json, sys
import numpy as np
from limosat.imagery import north_up_patch
cat = json.load(open(f"{sys.argv[1]}/control/catalogue.json"))
src = {}
for p in ["mar2020-2w-gated", "aug2020-2w-refield-gated"]:
    for f in json.load(open(f"/cluster/work/projects/nn9878k/seachu/method-neutral-benchmark/efficientloftr-production/{p}/control/catalogue.json"))["features"]:
        src[f["properties"]["scene_id"]] = f["properties"]["filepath"]
rng = np.random.default_rng(1)
for feat in cat["features"][: int(sys.argv[2]) if len(sys.argv) > 2 else 3]:
    m = feat["properties"]["filepath"]; frames = feat["properties"]["frames"]
    for k, fid in enumerate(frames):
        fp = src[fid]
        # random lattice-aligned tile centres around the frame
        p0, v0 = north_up_patch(fp, (0, 0), 8, 80.0, 3413, 32, 3)
        from limosat.imagery import projected_footprint
        foot = projected_footprint(fp); x0, y0, x1, y1 = foot.bounds
        for _ in range(3):
            c = (round(rng.uniform(x0, x1) / 80) * 80, round(rng.uniform(y0, y1) / 80) * 80)
            a, va = north_up_patch(fp, c, 512, 80.0, 3413, 32, 3)
            b, vb = north_up_patch(m, c, 512, 80.0, 3413, 32, 3)
            both = va & vb
            first = k == 0
            diff = np.abs(a[both].astype(int) - b[both].astype(int))
            print(feat["id"][:40], "frame", k, "valid frame", round(va.mean(), 3), "stitched", round(vb.mean(), 3),
                  "frame-valid but stitched-invalid", int((va & ~vb).sum()),
                  "equal share" if first else "equal share (later frame, overlap may differ)", round(float((diff == 0).mean()), 4) if both.any() else None,
                  "max diff", int(diff.max()) if both.any() else None, flush=True)
