"""Running tab of frames with problems in physical products: scans product sidecars (and optional make_physical logs)
and merges the result into a CSV that keeps earlier entries (one row per scene + issue).

Issues found automatically:
  nesz_rejected       a NESZ source was computed but not offered (implausible: < -50 dB over > 5 % of the data, or
                      >= -10 dB over > 0.1 %); detail names the sources and shares
  hv_banding_residual HV sub-swath step > 1 dB after the recipe's read-time denoising (method in detail)
  hv_denoise_none     no usable NESZ at all: HV is used without noise removal
  failed              make_physical reported a failure for the frame (from --logs)
Manual rows (other columns filled by hand) are kept as they are.

Usage: python frame_issues.py ISSUES_CSV PRODUCT_ROOT [PRODUCT_ROOT ...] [--logs LOG ...] [--note TEXT]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))  # a PYTHONPATH limosat (e.g. a minimal shim) wins
from limosat import mosaic  # noqa: E402

FIELDS = ["scene", "platform", "ipf", "issue", "detail", "action", "product_commit", "product_dir", "found"]


def scan_product(meta: dict, product_dir: str) -> list[dict]:
    rows = []
    base = {"scene": meta["scene"], "platform": meta.get("platform", meta["scene"][:3]), "ipf": meta["ipf_version"],
            "product_commit": meta.get("processing", {}).get("code_commit", "")[:7], "product_dir": product_dir}
    h = meta.get("hv_nesz", {})
    computed = {s for s, v in h.get("plausible_share", {}).items()}
    rejected = sorted(s for s in computed if not h.get("available", {}).get(s))
    if rejected:
        low, high = h.get("plausible_share", {}), h.get("above_minus10db_share", {})
        detail = "; ".join(f"{s}: >-50 dB {low.get(s, float('nan')):.3f}, >=-10 dB {high.get(s, float('nan')):.4f}"
                           for s in rejected)
        rows.append({**base, "issue": "nesz_rejected", "detail": detail, "action": "reader falls back"})
    method = mosaic.hv_method(mosaic.FIXMIX_DEFAULTS, meta)
    if method == "none":
        rows.append({**base, "issue": "hv_denoise_none", "detail": "no usable NESZ", "action": "HV used raw"})
    step = meta.get("banding", {}).get("hv_max_abs_step_db", {}).get(method)
    if step is not None and step > 1.0:
        rows.append({**base, "issue": "hv_banding_residual", "detail": f"{method}: {step:.2f} dB",
                     "action": "none (watch)"})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("roots", nargs="+")
    p.add_argument("--logs", nargs="*", default=[])
    a = p.parse_args()
    out = Path(a.csv)
    rows = {}
    if out.exists():
        with out.open() as handle:
            for r in csv.DictReader(handle):
                rows[(r["scene"], r["issue"])] = r
    today = date.today().isoformat()
    auto = {"nesz_rejected", "hv_banding_residual", "hv_denoise_none"}
    scanned = set()
    for root in a.roots:
        for f in sorted(glob.glob(f"{root}/**/*.json", recursive=True)):
            meta = json.loads(Path(f).read_text())
            if not str(meta.get("schema", "")).startswith("limosat-s1-physical-v2"):
                continue
            scanned.add(meta["scene"])
            for r in scan_product(meta, str(Path(f).parent)):
                key = (r["scene"], r["issue"])
                r["found"] = rows.get(key, {}).get("found") or today
                rows[key] = r
    # an automatic issue no longer present in a rescanned product (e.g. after a rebuild) is marked resolved
    for key, r in rows.items():
        if r["issue"] in auto and r["scene"] in scanned and not r["action"].startswith("resolved"):
            meta_rows = [m for m in glob.glob(f"{r['product_dir']}/{r['scene']}.json")]
            if meta_rows:
                current = {x["issue"] for x in scan_product(json.loads(Path(meta_rows[0]).read_text()), r["product_dir"])}
                if r["issue"] not in current:
                    r["action"] = f"resolved {today}"
    for key in [k for k, r in rows.items() if r["issue"] == "failed" and r["scene"] in scanned]:
        del rows[key]
    for log in a.logs:
        for line in Path(log).read_text(errors="replace").splitlines():
            m = re.match(r"\d+/\d+ (\S+) failed: (.*?) \d+ s$", line)
            if m and m.group(1) not in scanned:          # a later run made the product: not a standing failure
                key = (m.group(1), "failed")
                rows[key] = {"scene": m.group(1), "platform": m.group(1)[:3], "ipf": "", "issue": "failed",
                             "detail": m.group(2)[:200], "action": "rerun", "product_commit": "", "product_dir": "",
                             "found": rows.get(key, {}).get("found") or today}
    with out.open("w", newline="") as handle:
        w = csv.DictWriter(handle, FIELDS)
        w.writeheader()
        for key in sorted(rows):
            w.writerow({k: rows[key].get(k, "") for k in FIELDS})
    counts = {}
    for r in rows.values():
        counts[r["issue"]] = counts.get(r["issue"], 0) + 1
    print(f"{out}: {len(rows)} rows", counts)


if __name__ == "__main__":
    main()
