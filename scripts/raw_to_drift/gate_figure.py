"""M2 gate figure and table: how far the read-time runs are from the stored per-frame fixmix runs, on the scale of
(a) the smallest input perturbation we have, 16-bit vs 8-bit dB codes of the same products, and (b) real recipe
changes of the experiments (trained adapter adp_v1, production vae). Per AOI-week: coverage difference with its 95 %
CI, |vector difference| at nodes with an estimate in both runs (median, p90), share of nodes in one run only.
Usage (limosat env): python gate_figure.py OUT.png OUT.json"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_diff import EXP, compare, load  # noqa: E402

WEEKS = [(w, a) for w in ("jul", "oct") for a in ("R2-north-greenland-pack", "P1-fram", "P4-nansen-barents")]
COMBOS = [("fixmix_rt", "fixmix_rt8", "16-bit vs 8-bit codes (same products)", "#9a9a9a"),
          ("fixmix_pf", "fixmix_rt", "stored per-frame vs read time, v1 products", "#2a6fb0"),
          ("fixmix_rt", "fixmix_rt2", "v1 vs v2 products (HV denoised at read time, 80 m)", "#6a51a3"),
          ("fixmix_pf", "fixmix_rt2", "stored per-frame vs read time, v2 products (the gate)", "#41ab5d"),
          ("fixmix_pf", "adp_v1", "fixmix vs trained adapter adp_v1", "#e08a2c"),
          ("fixmix_pf", "vae", "fixmix vs production vae", "#c23b3b")]
if len(sys.argv) > 3:                       # optional: only the named combos, e.g. "rt-rt8,pf-rt2"
    keep = sys.argv[3].split(",")
    COMBOS = [c for c in COMBOS if f"{c[0].removeprefix('fixmix_')}-{c[1].removeprefix('fixmix_')}" in keep]


def done(run):
    t = EXP / "runs" / run / "logs/timing.txt"
    return t.exists() and "compose" in t.read_text() and (EXP / "runs" / run / "work/pair-products/primary").exists()


def main():
    rows = []
    cache = {}
    for w, aoi in WEEKS:
        for ref, test, label, _ in COMBOS:
            r1, r2 = f"{w}-{aoi}-{ref}", f"{w}-{aoi}-{test}"
            if not (done(r1) and done(r2)):
                continue
            for r in (r1, r2):
                if r not in cache:
                    cache[r] = load(r)
            rows.append({"window": w, "aoi": aoi, "ref": ref, "test": test, **compare(cache[r1], cache[r2])})
            print(json.dumps(rows[-1]), flush=True)
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.2))
    labels = [f"{w} {a.split('-')[0]}" for w, a in WEEKS]
    x = np.arange(len(WEEKS))
    width = 0.8 / len(COMBOS)
    for k, (ref, test, label, colour) in enumerate(COMBOS):
        get = lambda key: [next((r[key] for r in rows if (r["window"], r["aoi"], r["ref"], r["test"]) == (w, a, ref, test)), np.nan)
                           for w, a in WEEKS]
        cov, ci = np.array(get("cov_diff_pp"), float), get("cov_diff_ci")
        lo = np.array([c[0] if isinstance(c, list) else np.nan for c in ci]); hi = np.array([c[1] if isinstance(c, list) else np.nan for c in ci])
        off = x + (k - (len(COMBOS) - 1) / 2) * width
        axes[0].bar(off, cov, width, color=colour, label=label)
        axes[0].errorbar(off, cov, yerr=[cov - lo, hi - cov], fmt="none", ecolor="k", lw=0.8, capsize=2)
        axes[1].bar(off, get("diff_median_m"), width, color=colour)
        axes[2].bar(off, get("diff_p90_m"), width, color=colour)
        axes[3].bar(off, np.array(get("share_in_one_only"), float) * 100, width, color=colour)
    titles = ["coverage difference, test - ref (pp, 95% CI over pairs)", "|vector difference| median (m), nodes in both",
              "|vector difference| p90 (m)", "nodes with an estimate in one run only (%)"]
    for ax, t in zip(axes, titles):
        ax.set_xticks(x, labels, rotation=30, ha="right"); ax.set_title(t, fontsize=10); ax.axhline(0, color="k", lw=0.6)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("M2 gate: read-time fixmix from physical products vs the stored per-frame fixmix runs (same pairs)", fontsize=11)
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=85)


if __name__ == "__main__":
    main()
