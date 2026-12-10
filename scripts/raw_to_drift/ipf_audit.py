"""Per-IPF-group audit of v2 physical products: HV sub-swath banding per read-time denoising method, border noise,
below-noise share, NERSC coefficient availability. Table (JSON + text) and figures.

Usage: python ipf_audit.py OUT_DIR PRODUCT_DIR [PRODUCT_DIR ...]"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from limosat import physical  # noqa: E402

# "<source>_flattened" (raw - NESZ + mean NESZ) measures the NESZ shape error; "<source>_texture" is what the
# texture filter outputs (its smoothing towards the mean NESZ also hides steps at the noise floor).
METHODS = ["none"] + [f"{s}_{k}" for s in physical.NESZ_SOURCES for k in ("flattened", "texture")]
GROUP_ORDER = ["ipf<2.50", "2.50<=ipf<2.90", "2.90<=ipf<3.40", "ipf>=3.40", "S1C", "S1D"]


def rows_from(dirs):
    out = []
    for d in dirs:
        for j in sorted(Path(d).glob("*.json")):
            m = json.loads(j.read_text())
            if m.get("schema") != physical.SCHEMA:
                continue
            band = m["banding"]["hv_max_abs_step_db"]
            out.append({
                "scene": m["scene"], "platform": m["platform"], "ipf": m["ipf_version"],
                "group": physical.ipf_group(m["ipf_version"], m["platform"]),
                "nesz_available": physical.nesz_available(m),
                "nersc_available": m["hv_nesz"]["nersc_available"], "nersc_key": m["hv_nesz"]["nersc_keys"]["ns_key"],
                "banding_db": {k: band.get(k) for k in METHODS},
                "banding_hh_db": m["banding"]["hh_max_abs_step_db"],
                "below_noise_share": m["hv_below_noise_share_sea"],
                "border": {k: m["border_noise"].get(k) for k in ("method", "near_px_40m", "far_px_40m", "pixels_80m")},
                "seconds": m.get("seconds"), "tif": str(j.with_suffix(".tif")),
            })
    return out


def quicklook(rows, out_png, per_group=1):
    picks = []
    for g in GROUP_ORDER:
        cand = [r for r in rows if r["group"] == g]
        if cand:
            cand.sort(key=lambda r: -(r["banding_db"].get("none") or 0))
            picks.append(cand[len(cand) // 2])
    show = ["none", "esa_texture", "nersc_texture", "nersc_tg_texture"]
    fig, axes = plt.subplots(len(picks), len(show) + 1, figsize=(3.2 * (len(show) + 1), 3.2 * len(picks)))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(picks):
        f = physical.read_frame.__wrapped__(r["tif"])
        s = 4
        hh = f.hh_db[::s, ::s].copy(); hh[~f.data[::s, ::s]] = np.nan
        axes[i, 0].imshow(hh, cmap="gray", vmin=-30, vmax=-5)
        axes[i, 0].set_title(f"{r['scene'][:25]}\nIPF {r['ipf']} ({r['group']})  HH", fontsize=8)
        border = f.mask[::s, ::s] == physical.MASK_BORDER
        if border.any():
            yy, xx = np.nonzero(border); axes[i, 0].scatter(xx, yy, s=0.2, c="orange")
        for k, method in enumerate(show):
            ax = axes[i, k + 1]
            if method == "none":
                hv = f.hv_db
            else:
                src = physical.nesz_source(method)
                if f.nesz_db.get(src) is None:
                    ax.set_title(f"{method}: no coefficients", fontsize=8); ax.axis("off"); continue
                lin = physical.hv_denoised(physical.db_to_linear(f.hv_db), physical.db_to_linear(f.nesz_db[src]),
                                           method, valid=f.data)
                with np.errstate(divide="ignore", invalid="ignore"):
                    hv = np.where(lin > 0, 10 * np.log10(lin), -40.0)
            hv = hv[::s, ::s].copy(); hv[~f.data[::s, ::s]] = np.nan
            ax.imshow(hv, cmap="gray", vmin=-35, vmax=-18)
            b = r["banding_db"].get(method)
            ax.set_title(f"HV {method}  banding {b:.2f} dB" if b is not None else f"HV {method}", fontsize=8)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(out_png, dpi=100); plt.close(fig)


def summary_figure(rows, out_png):
    groups = [g for g in GROUP_ORDER if any(r["group"] == g for r in rows)]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = {"none": "#999999", "esa_flattened": "#9ecae1", "esa_texture": "#3182bd",
              "nersc_flattened": "#fdae6b", "nersc_texture": "#e6550d",
              "nersc_tg_flattened": "#a1d99b", "nersc_tg_texture": "#31a354"}
    width = 0.12
    for k, m in enumerate(METHODS):
        for i, g in enumerate(groups):
            v = [r["banding_db"][m] for r in rows if r["group"] == g and r["banding_db"].get(m) is not None]
            if not v:
                continue
            x = i + (k - 3) * width
            ax.scatter(np.full(len(v), x) + np.random.default_rng(k).uniform(-0.04, 0.04, len(v)), v, s=8,
                       color=colors[m], alpha=0.5)
            ax.plot([x - 0.06, x + 0.06], [np.median(v)] * 2, color=colors[m], lw=2.5, label=m if i == 0 else None)
    ax.axhline(1.0, color="k", ls="--", lw=0.8)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{g}\n(n={sum(r['group'] == g for r in rows)})" for g in groups])
    ax.set_ylabel("largest HV step across a sub-swath boundary (dB)")
    ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 12)
    ax.set_title("HV banding by processing-baseline group and read-time denoising (dashed: 1 dB flag)")
    ax.legend(fontsize=8, ncol=5, loc="upper right")
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    rows = rows_from(sys.argv[2:])
    (out / "ipf_audit.json").write_text(json.dumps(rows, indent=1))
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    lines = []
    for g in GROUP_ORDER:
        rs = by.get(g, [])
        if not rs:
            continue
        ipfs = sorted({r["ipf"] for r in rs})
        med = {m: np.median([r["banding_db"][m] for r in rs if r["banding_db"].get(m) is not None] or [np.nan])
               for m in METHODS}
        share1 = {m: np.mean([(r["banding_db"][m] or 0) > 1 for r in rs if r["banding_db"].get(m) is not None]
                             or [np.nan]) for m in METHODS}
        border = [r["border"]["near_px_40m"]["median"] for r in rs if r["border"].get("near_px_40m")]
        avail = {s: sum(bool(r["nesz_available"].get(s)) for r in rs) for s in physical.NESZ_SOURCES}
        lines.append(f"{g:16s} n={len(rs):3d} IPF {ipfs[0]}-{ipfs[-1]} NESZ available " +
                     " ".join(f"{s} {avail[s]}/{len(rs)}" for s in avail) +
                     " | median banding " + " ".join(f"{m} {med[m]:.2f}" for m in METHODS) +
                     " | share > 1 dB " + " ".join(f"{m} {share1[m]:.0%}" for m in METHODS) +
                     (f" | border near median {np.median(border):.0f} px (40 m)" if border else ""))
    text = "\n".join(lines)
    (out / "ipf_audit.txt").write_text(text + "\n")
    print(text)
    summary_figure(rows, out / "ipf_banding.png")
    quicklook(rows, out / "ipf_quicklooks.png")


if __name__ == "__main__":
    main()
