"""Preprocessing experiment, step 0b: find (and optionally download) raw S1 EW GRDM HH+HV frames from ASF that
intersect a case AOI in its window but are missing on Vega. Downloads are transient: make_arms.py reads them and
the run script deletes them once the arm frames exist. Credentials: ~/.netrc (urs.earthdata.nasa.gov).

Usage: python fetch_missing.py CASES_JSON OUT_DIR [--download] [--aoi ID ...] [--window W ...] [--vega-root DIR ...]
Writes OUT_DIR/missing_<window>.json {aoi: [granule names]} and, with --download, OUT_DIR/raw/<window>/*.zip"""
import argparse, json
from pathlib import Path

import asf_search as asf
from pyproj import Transformer
from shapely.geometry import box
from shapely.ops import transform

TO_LONLAT = Transformer.from_crs(3413, 4326, always_xy=True).transform


def lonlat_parts(polygon_3413):
    """The AOI in lon/lat, split at the antimeridian (ASF rejects polygons that cross it)."""
    from shapely.affinity import translate
    lonlat = transform(TO_LONLAT, polygon_3413.segmentize(20e3))
    xs = [x for x, _ in lonlat.exterior.coords]
    if max(xs) - min(xs) < 180:
        return [lonlat]
    shifted = transform(lambda x, y: ([v % 360 for v in x] if hasattr(x, "__iter__") else x % 360, y), lonlat)
    east, west = shifted.intersection(box(0, -90, 180, 90)), shifted.intersection(box(180, -90, 360, 90))
    return [g for g in (east, translate(west, -360)) if not g.is_empty]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases"); p.add_argument("out")
    p.add_argument("--download", action="store_true")
    p.add_argument("--aoi", action="append"); p.add_argument("--window", action="append")
    p.add_argument("--vega-root", action="append", default=[], help="directories holding raw frames already")
    p.add_argument("--processes", type=int, default=4)
    a = p.parse_args()
    cases = json.loads(Path(a.cases).read_text())
    have = {q.name.split(".")[0] for r in a.vega_root for q in Path(r).iterdir()}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for window, (start, stop) in cases["windows"].items():
        if a.window and window not in a.window:
            continue
        missing, results = {}, {}
        for aoi in cases["aois"]:
            if window not in aoi["windows"] or (a.aoi and aoi["id"] not in a.aoi):
                continue
            (cx, cy), h = aoi["centre_km"], aoi["size_km"] / 2
            found = []
            for part in lonlat_parts(box(1e3 * (cx - h), 1e3 * (cy - h), 1e3 * (cx + h), 1e3 * (cy + h))):
                found += asf.geo_search(platform=[asf.PLATFORM.SENTINEL1], beamMode=["EW"], processingLevel=["GRD_MD"],
                                        polarization=["HH+HV"], start=f"{start}T00:00:00Z", end=f"{stop}T00:00:00Z",
                                        intersectsWith=part.wkt)
            names = sorted({r.properties["sceneName"] for r in found})
            missing[aoi["id"]] = [n for n in names if n not in have]
            results.update({r.properties["sceneName"]: r for r in found if r.properties["sceneName"] not in have})
            print(window, aoi["id"], len(names), "at ASF,", len(missing[aoi["id"]]), "missing on Vega", flush=True)
        (out / f"missing_{window}.json").write_text(json.dumps(missing, indent=1))
        sizes = [r.properties.get("bytes") or 0 for r in results.values()]
        print(window, len(results), "unique missing frames,", round(sum(sizes) / 1e9, 1), "GB", flush=True)
        if a.download and results:
            target = out / "raw" / window; target.mkdir(parents=True, exist_ok=True)
            session = asf.ASFSession()  # uses ~/.netrc
            asf.ASFSearchResults(list(results.values())).download(path=str(target), session=session,
                                                                  processes=a.processes)


if __name__ == "__main__":
    main()
