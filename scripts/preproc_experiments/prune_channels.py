"""Delete rendered channel passes (e.g. t_hh t_hv) except those of the 20 T3 test pairs, to save Home quota.
Usage: python prune_channels.py ARM [ARM ...]"""
import glob, json, os, sys
from pathlib import Path

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
keep = set()
for r in json.loads((EXP / "t3/pairs.json").read_text()):
    keep |= {r["source"], r["target"]}
n = 0
for arm in sys.argv[1:]:
    for f in glob.glob(str(EXP / "passes/aug" / "*" / arm / "*.tiff")):
        if Path(f).stem not in keep:
            os.remove(f); n += 1
print(f"pruned {n} files of {sys.argv[1:]}")
