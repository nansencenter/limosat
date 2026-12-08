"""Find stitched passes damaged by a full disk: unreadable sidecar json or unreadable pass tiff. With --fix both are
removed so stream_aoi.py redoes that pass. Usage: python verify_passes.py PASS_ROOT [--fix]   (e.g. $EXP/passes/aug)"""
import json, sys
from pathlib import Path

import rasterio

root, fix = Path(sys.argv[1]), "--fix" in sys.argv
bad = 0
for side in sorted(root.glob("*/*/*.json")):
    tif = side.with_suffix(".tiff")
    reason = None
    try:
        feature = json.loads(side.read_text())["feature"]
    except Exception:
        reason = "sidecar"
        feature = None
    if reason is None and feature is not None:
        try:
            with rasterio.open(tif) as src:
                src.read(1, out_shape=(max(1, src.height // 16), max(1, src.width // 16)))
                src.read(2, out_shape=(max(1, src.height // 16), max(1, src.width // 16)))
        except Exception:
            reason = "tiff"
    if reason:
        bad += 1
        print(reason, side.relative_to(root))
        if fix:
            side.unlink(missing_ok=True); tif.unlink(missing_ok=True)
for tmp in root.glob("*/*/*.tmp"):
    print("tmp", tmp.relative_to(root)); bad += 1
    if fix:
        tmp.unlink()
print(bad, "damaged", "(removed)" if fix else "")
