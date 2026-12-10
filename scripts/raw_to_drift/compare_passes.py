"""M2 image check: render mosaic passes at read time over their whole lattice extent and compare them with the stored
stitched per-frame fixmix pass images they mirror (manifest key 'mirrors'). Reports valid-area agreement, uint8 level
differences, render time, and draws stored | read-time | difference for the pass with the most frames.
Usage (limosat env): python compare_passes.py MANIFEST_DIR OUT_DIR [--max-passes N]"""
import argparse, json, time
from pathlib import Path

import numpy as np
import rasterio

from limosat import mosaic


def main():
    p = argparse.ArgumentParser(); p.add_argument("manifests"); p.add_argument("out")
    p.add_argument("--max-passes", type=int, default=1000)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, best = [], None
    for path in sorted(Path(a.manifests).glob(f"*{mosaic.SUFFIX}"))[: a.max_passes]:
        m = mosaic.load_manifest(str(path))
        doc = json.loads(path.read_text())
        with rasterio.open(doc["mirrors"]) as src:
            stored, stored_valid = src.read(1), src.read(2) < 3
        mosaic._BLOCKS.clear()
        t0 = time.time()
        image, valid = mosaic.render_window(m, m.col0, m.row0, m.width, m.height)
        seconds = time.time() - t0
        both = valid & stored_valid
        d = image.astype(np.int16) - stored.astype(np.int16)
        r = {"pass": m.pass_id, "frames": len(m.frames), "pixels": int(stored_valid.sum()),
             "valid_agree": float((valid == stored_valid).mean()),
             "only_stored": int((stored_valid & ~valid).sum()), "only_read": int((valid & ~stored_valid).sum()),
             "mean_abs": float(np.abs(d[both]).mean()) if both.any() else None,
             "p95_abs": float(np.percentile(np.abs(d[both]), 95)) if both.any() else None,
             "corr": float(np.corrcoef(image[both], stored[both])[0, 1]) if both.sum() > 100 else None,
             "render_s": seconds, "mpx_per_s": stored.size / 1e6 / seconds}
        rows.append(r)
        print(json.dumps(r), flush=True)
        if best is None or (len(m.frames), r["pixels"]) > (best[0], best[1]):
            best = (len(m.frames), r["pixels"], m.pass_id, stored, stored_valid, image, valid)
    (out / "compare_passes.json").write_text(json.dumps(rows, indent=1))
    if best:
        figure(out / f"pass_{best[2][:3]}_{best[2][17:32]}.png", *best[2:])


def figure(path, pass_id, stored, stored_valid, image, valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.where(valid & stored_valid, image.astype(int) - stored.astype(int), np.nan)
    fig, ax = plt.subplots(2, 3, figsize=(19, 12.5))
    h, w = stored.shape
    zoom = (slice(h // 2 - 400, h // 2 + 400), slice(w // 2 - 400, w // 2 + 400))
    for row, sl, label in ((0, (slice(None), slice(None)), "whole AOI pass"), (1, zoom, "800 x 800 px zoom (64 km)")):
        ax[row, 0].imshow(np.where(stored_valid, stored, np.nan)[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax[row, 0].set_title(f"stored: per-frame fixmix, stitched ({label})", fontsize=10)
        ax[row, 1].imshow(np.where(valid, image, np.nan)[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax[row, 1].set_title(f"read time: physical products, virtual mosaic ({label})", fontsize=10)
        im = ax[row, 2].imshow(d[sl], cmap="RdBu_r", vmin=-40, vmax=40, interpolation="nearest")
        ax[row, 2].set_title("read time - stored (uint8 levels)", fontsize=10)
        fig.colorbar(im, ax=ax[row, 2], fraction=0.04)
    if zoom:
        r0, c0 = zoom[0].start, zoom[1].start
        ax[0, 0].add_patch(plt.Rectangle((c0, r0), 800, 800, fill=False, ec="yellow", lw=1))
    for axis in ax.ravel():
        axis.set_xticks([]); axis.set_yticks([])
    fig.suptitle(pass_id, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=75); plt.close(fig)


if __name__ == "__main__":
    main()
