"""Figure for banding_check.py: metric per frame for raw / ESA thermal / NERSC texture HV, and the range profiles of
the frame with the largest ESA-thermal banding. Usage: python plot_banding.py banding_check.json OUT.png"""
import json, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

results = [r for r in json.load(open(sys.argv[1])) if "error" not in r]
names = [("raw", "raw HV (noise floor in)", "#9a9a9a"), ("esa_thermal", "ESA thermal removal", "#e08a2c"),
         ("nersc_texture", "NERSC thermal + texture (product)", "#2a6fb0")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1, 1.25]})
x = np.arange(len(results))
for k, (key, label, colour) in enumerate(names):
    v = [r[key]["max_abs_step_db"] or 0 for r in results]
    a1.bar(x + (k - 1) * 0.27, v, 0.27, label=label, color=colour)
a1.axhline(1.0, color="k", lw=0.8, ls="--"); a1.text(len(results) - 0.5, 1.03, "flag 1.0 dB", ha="right", fontsize=9)
a1.set_xticks(x, [r["scene"][:3] + " " + r["scene"][17:30] for r in results], rotation=60, ha="right", fontsize=8)
a1.set_ylabel("max |HV step| across sub-swath boundaries (dB)")
a1.set_title("banding metric: low-backscatter blocks, 1 km strips either side of each boundary", fontsize=10)
a1.legend(fontsize=9)
worst = max(results, key=lambda r: r["esa_thermal"]["max_abs_step_db"] or 0)
for key, label, colour in names:
    prof = np.array(worst["profiles"][key], float)
    a2.plot(np.arange(prof.size) * 2 * 0.08, prof, color=colour, lw=1, label=label)
for c in worst["boundaries_col"]:
    if c is not None:
        a2.axvline(c * 2 * 0.08 * 2 / 2, color="k", lw=0.6, ls=":")
a2.set_xlabel("range distance (km)"); a2.set_ylabel("median HV over low-backscatter rows (dB)")
a2.set_title(f"{worst['scene'][:48]}  ({worst['low_rows']} rows)", fontsize=9)
a2.legend(fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=90)
