"""Set up small runs that keep every raw match for a few chosen pairs (the scored runs were compacted, which drops
the per-match arrays). Each case becomes its own window holding only the two passes' frames, so stream_aoi.py and
run_arm.sh work unchanged and the planner sees just that pair.
Usage (rank5 env): python raw_cases.py   -> writes $EXP/lists/frames_<case>.json and code/cases_raw.json"""
import json, os
from pathlib import Path

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
HERE = Path(__file__).resolve().parent
# case: (source window, AOI, scored run used to look up the passes, source pass prefix, target pass prefix, note)
CASES = {
    "rawb": ("aug", "P4-nansen-barents", "S1A_EW_GRDM_1SDH_20200804T042803", "S1B_EW_GRDM_1SDH_20200806T045919",
             "Barents, largest fixmix loss in August: islands (Franz Josef Land), open water, fast ice"),
    "rawf": ("jul", "P1-fram", "S1B_EW_GRDM_1SDH_20200718T082535", "S1A_EW_GRDM_1SDH_20200719T081803",
             "Fram, largest fixmix gain in July: marginal ice zone, coast"),
    "rawg": ("aug", "R2-north-greenland-pack", "S1B_EW_GRDM_1SDH_20200806T144949", "S1B_EW_GRDM_1SDH_20200807T153044",
             "north Greenland pack, largest fixmix gain in August: melt pack (the good case)"),
}


def main():
    base = json.loads((HERE / "cases.json").read_text())
    aois = {a["id"]: a for a in base["aois"]}
    out = {"windows": {}, "note": "Raw-match cases (9 Dec 2026), one pair each; see raw_cases.py.", "aois": []}
    used = {}
    for case, (window, aoi, src, tgt, note) in CASES.items():
        run = EXP / "runs" / f"{window}-{aoi}-fixmix_pf"
        cat = json.loads((run / "control/catalogue.json").read_text())["features"]
        scenes = [s for f in cat if f["id"].startswith((src, tgt)) for s in f["properties"]["frames"]]
        frames = json.loads((EXP / "lists" / f"frames_{window}.json").read_text())[aoi]
        chosen = [p for p in frames if Path(p).name.removesuffix(".zip").removesuffix(".SAFE") in scenes]
        (EXP / "lists" / f"frames_{case}.json").write_text(json.dumps({aoi: chosen}, indent=1))
        out["windows"][case] = ["1900-01-01", "1900-01-02"]   # unused: frames are listed directly
        used.setdefault(aoi, []).append(case)
        print(case, aoi, len(chosen), "frames:", note)
    for aoi, cases in used.items():
        out["aois"].append(dict(aois[aoi], windows=cases))
    (HERE / "cases_raw.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
