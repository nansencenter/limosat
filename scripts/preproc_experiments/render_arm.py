"""Render a T3 setting as a new arm for whole AOIs, so it can run through the full pipeline (run_arm.sh).

Reads the stitched no-CLAHE passes passes/<window>/<aoi>/{hh_ia_noclahe,hvtex_ia_noclahe}/<pass>.tiff, renders the
setting exactly as t3_sweep.py does (smoothing in dB, stretch, HH+HV blend, CLAHE per stitched pass) and writes
passes/<window>/<aoi>/<arm>/<pass>.{tiff,json} (sidecar copied from hh_ia_noclahe). Then run stitch_aoi.py for the arm
to build its catalogue.
Usage: python render_arm.py WINDOW AOI ARM SETTING [--workers 8]"""
import argparse, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import t3_sweep as t3  # noqa: E402


def _one(args):
    window, aoi, arm, setting, pid = args
    base = t3.EXP / "passes" / window / aoi
    out = base / arm / f"{pid}.tiff"
    if out.exists() and out.with_suffix(".json").exists():
        _sidecar(base, arm, pid)   # refresh: early sidecars pointed at hh_ia_noclahe
        return "exists"
    t3.render_pass((arm, setting, aoi, pid, out))
    _sidecar(base, arm, pid)
    return "ok"


def _sidecar(base, arm, pid):
    """Copy the hh_ia_noclahe sidecar, pointing its filepath at this arm's tiff (the catalogue is built from it)."""
    text = (base / "hh_ia_noclahe" / f"{pid}.json").read_text()
    (base / arm / f"{pid}.json").write_text(text.replace("/hh_ia_noclahe/", f"/{arm}/"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("window"); p.add_argument("aoi"); p.add_argument("arm"); p.add_argument("setting")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.setting not in t3.SETTINGS or "ref" in t3.SETTINGS[a.setting]:
        sys.exit(f"unknown or ref setting {a.setting}")
    base = t3.EXP / "passes" / a.window / a.aoi
    # render_pass reads T3/cache/<arm>/<pass>.tiff: point a private cache at this AOI's passes
    fake = t3.EXP / "tmp" / f"render_{a.window}_{a.aoi}"
    (fake / "cache").mkdir(parents=True, exist_ok=True)
    for arm in ("hh_ia_noclahe", "hvtex_ia_noclahe"):
        link = fake / "cache" / arm
        if not link.exists():
            os.symlink(base / arm, link)
    t3.T3 = fake
    pids = sorted(f.stem for f in (base / "hh_ia_noclahe").glob("*.json")
                  if (base / "hvtex_ia_noclahe" / f"{f.stem}.tiff").exists() and (base / "hh_ia_noclahe" / f"{f.stem}.tiff").exists())
    missing = sorted(f.stem for f in (base / "hh_ia_noclahe").glob("*.json"))
    missing = [m for m in missing if m not in pids]
    (base / a.arm).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(fake),)) as ex:
        res = list(ex.map(_one, [(a.window, a.aoi, a.arm, a.setting, pid) for pid in pids]))
    print(f"{a.window} {a.aoi} {a.arm} ({a.setting}): {res.count('ok')} rendered, {res.count('exists')} existed, "
          f"{len(missing)} passes without both inputs {missing[:3]}")


def _init(fake):
    t3.T3 = Path(fake)


if __name__ == "__main__":
    main()
