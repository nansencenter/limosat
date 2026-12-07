"""Preprocessing experiment, step 0: raw frames on Vega that intersect each case AOI in each window.

Footprints come from manifest.safe (zip or SAFE, nothing is extracted). Writes OUT/frames_<window>.json:
{aoi_id: [frame paths]} plus frames_<window>.txt (unique frames, the make_arms.py input).
Usage: python select_frames.py CASES_JSON OUT_DIR RAW_ROOT [RAW_ROOT ...]   (RAW_ROOT = .../sentinel1/2020/MM)"""
import json, re, sys, zipfile
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import Polygon, box
from shapely.ops import transform

TIME = re.compile(r"_(\d{8})T\d{6}_")
COORDS = re.compile(r"<gml:coordinates>([^<]+)</gml:coordinates>")
TO_3413 = Transformer.from_crs(4326, 3413, always_xy=True).transform


def footprint(path: Path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("manifest.safe"))
            text = z.read(name).decode()
    else:
        text = (path / "manifest.safe").read_text()
    lat_lon = [tuple(map(float, p.split(","))) for p in COORDS.search(text).group(1).split()]
    return transform(TO_3413, Polygon([(lon, lat) for lat, lon in lat_lon]))


def main(cases_path, out_dir, *roots):
    cases = json.loads(Path(cases_path).read_text())
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    frames = sorted(p for r in roots for p in Path(r).iterdir()
                    if p.name.startswith("S1") and "_EW_GRDM_1SDH_" in p.name and p.suffix in (".zip", ".SAFE"))
    for window, (start, stop) in cases["windows"].items():
        day0, day1 = start.replace("-", ""), stop.replace("-", "")
        chosen = [f for f in frames if day0 <= TIME.search(f.name).group(1) < day1]
        aois = {a["id"]: box(*(1000 * (c - a["size_km"] / 2) for c in a["centre_km"]),
                             *(1000 * (c + a["size_km"] / 2) for c in a["centre_km"]))
                for a in cases["aois"] if window in a["windows"]}
        hits = {k: [] for k in aois}
        for f in chosen:
            try:
                fp = footprint(f)
            except Exception as error:
                print("no footprint", f, error, flush=True)
                continue
            for k, aoi in aois.items():
                if fp.intersects(aoi) and fp.intersection(aoi).area > 0.05 * aoi.area:
                    hits[k].append(str(f))
        unique = sorted({f for v in hits.values() for f in v})
        (out / f"frames_{window}.json").write_text(json.dumps(hits, indent=1))
        (out / f"frames_{window}.txt").write_text("\n".join(unique) + "\n")
        print(window, len(chosen), "frames in window;", len(unique), "touch an AOI;",
              {k: len(v) for k, v in hits.items()}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
