"""M1: does the thermal-banding metric of make_physical.py separate banded from clean HV? (preprocessing env)
For each frame, HV at 80 m in three versions: raw (noise floor included), ESA thermal-noise removal (s1denoise
remove_thermal_noise, ESA vectors), and the physical product's NERSC thermal + texture removal; the metric for each,
and mean range profiles over low-backscatter rows for a figure.
Usage: python banding_check.py OUT_DIR FRAMES.txt [--workers N]"""
import argparse, importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("make_physical", HERE / "make_physical.py")
mp = importlib.util.module_from_spec(spec); sys.modules["make_physical"] = mp; spec.loader.exec_module(mp)


def one(frame):
    from nansat import Nansat
    from s1denoise import Sentinel1Image
    mp._safe_splines()
    scene = Path(frame).name.removesuffix(".zip")
    try:
        n = Nansat(frame, mapper="sentinel1_l1")
        raw = mp.downsample_mean_2x2(np.asarray(n["sigma0_HV"], np.float32))
        image = Sentinel1Image(frame)
        versions = {"raw": raw}
        versions["esa_thermal"] = mp.downsample_mean_2x2(np.asarray(image.remove_thermal_noise("HV", algorithm="ESA"), np.float32))
        try:
            versions["nersc_texture"] = mp.downsample_mean_2x2(np.asarray(image.remove_texture_noise("HV", algorithm="NERSC"), np.float32))
            alg = "NERSC"
        except Exception:
            versions["nersc_texture"] = mp.downsample_mean_2x2(np.asarray(image.remove_texture_noise("HV", algorithm="ESA"), np.float32))
            alg = "ESA"
        swath = image.subswathIndexMap("HV")[::2, ::2]
        bounds = mp.subswath_boundaries(swath)
        out = {"scene": scene, "texture_algorithm": alg, "ipf": float(image.IPFversion)}
        low_rows = None
        for name, lin in versions.items():
            db = mp._db(lin)
            items = mp.banding(db, bounds, mp.BANDING_LOW_DB)
            out[name] = {"items": items, "max_abs_step_db": mp.banding_summary(items)}
            if name == "nersc_texture":
                low_rows = np.nanmedian(db, axis=1) < mp.BANDING_LOW_DB
        if low_rows is None or low_rows.sum() < 50:
            low_rows = np.ones(raw.shape[0], bool)
        out["profiles"] = {name: np.nanmedian(mp._db(lin)[low_rows], axis=0)[::2].round(3).tolist()
                           for name, lin in versions.items()}
        out["boundaries_col"] = [int(np.median(b[b > 0])) // 2 if (b > 0).any() else None for b in bounds]
        out["low_rows"] = int(low_rows.sum())
        return out
    except Exception as error:
        return {"scene": scene, "error": str(error)}


def main():
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("frames"); p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    frames = [l.strip() for l in Path(a.frames).read_text().splitlines() if l.strip()]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(one, frames))
    for r in results:
        if "error" in r:
            print(r["scene"], "ERROR", r["error"]); continue
        print(r["scene"][:32], r["texture_algorithm"], {k: r[k]["max_abs_step_db"] for k in ("raw", "esa_thermal", "nersc_texture")})
    (Path(a.out) / "banding_check.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
