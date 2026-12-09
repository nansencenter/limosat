"""T3: ELoFTR-oriented preprocessing sweep on ~20 summer pairs, forward (A->B) and reverse (B->A).

Inputs are the stitched summer passes, re-rendered per setting from two cached no-CLAHE dB codes:
  hh  = passes/aug/<aoi>/hh_ia_noclahe     (IA-corrected HH dB, -33..-5 dB in 0..255, 0.11 dB steps)
  hv  = passes/aug/<aoi>/hvtex_ia_noclahe  (IA-corrected texture-denoised HV dB, -40..-16 dB, 0.094 dB steps)
Speckle at 80 m is ~2 dB, so the 8-bit dB code does not limit any setting; values outside the ranges stay clipped.

Each setting renders every needed pass (smoothing in dB, stretch, optional HH+HV fusion, CLAHE) and matches each pair
with limosat's production PairProcessor (same EfficientLoFTR model, tiling, coarse routing, gates and field
estimation as the `pairs` stage, config from the R2 hh_ia run). Differences from a full run: no plan/compose stages
(pairs are fixed: the summer runs' primary pairs), CLAHE is applied per stitched pass instead of per frame (tile size
given in pixels; the arms use a 64x64 grid per ~5000-px frame, i.e. ~78 px), and reverse pairs bypass the
chronology check (elapsed time is taken as its absolute value). The `ref_*` settings use the arms' own pass images to
measure the harness difference.

Subcommands (rank5 env, PYTHONPATH=$LIMOSAT_SRC):
  select                 choose pairs from the tier-A summer runs, write $EXP/t3/pairs.json and passes_<aoi>.txt
  cache                  hardlink the hh cache passes into $EXP/t3/cache (hv cache is made by stream_aoi.py)
  run [--workers 4] [--only s1,s2]   render + match every setting (resumable), results in $EXP/t3/results
  render SETTING         render one setting only (for a visual check)
"""
import argparse, hashlib, json, math, os, shutil, sys, time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
# T3_WINDOW=jan runs the winter sweep (T3w) in $EXP/t3_jan with its own pairs and a reduced setting list.
WINDOW = os.environ.get("T3_WINDOW", "aug")
T3 = EXP / ("t3" if WINDOW == "aug" else f"t3_{WINDOW}")
if WINDOW == "aug":
    AOIS = {"R2-north-greenland-pack": 7, "P1-fram": 7, "P4-nansen-barents": 6}
    SELECT_ARMS = ("vae", "hh_ia", "hh_ia_ml", "hhhv_snr", "vae_hvtex")
else:
    AOIS = {"R2-north-greenland-pack": 10, "P2-beaufort-shear": 10}
    SELECT_ARMS = ("vae", "hh_ia")
CONFIG_RUN = f"{WINDOW}-R2-north-greenland-pack-hh_ia"
WINTER_SETTINGS = ("hh_D", "hh_gauss1", "hh_gauss1_tile160", "fus_D", "fus_nogate", "fus_nogate_hv03",
                   "fus_nogate_hv07", "fus_nogate_gauss1_tile160", "fus_nogate_hv07_gauss1", "fus_nogate_hv10",
                   "fus_nogate_hv03_gauss1", "ref_vae", "hv_gauss1_tile160", "t7_w10", "t7_w07", "t7_w05", "t7_w03",
                   "t7s_w05", "t7s_w07", "t7max", "t7smax")
HH_CODE, HV_CODE = (-33.0, -5.0), (-40.0, -16.0)
HV_FLOOR_DB, HV_RAMP_DB = -28.0, 6.0
CELL_KM = 5.0
MIN_COVER = 0.02   # pairs no arm can match (open water, tiny overlap) tell the sweep nothing

# ---------------------------------------------------------------------------------------------------- settings
# One-at-a-time around the current default D (no smoothing, fixed range, CLAHE clip 2 on ~78 px tiles), plus a few
# combinations. base: "hh" (IA-corrected HH) or "fus" (HH + HV texture blended by HV SNR, as hhhv_snr).
D = dict(base="hh", smooth=None, stretch=("fixed", -33.0, -5.0), clahe=(2.0, 78), hv_max=0.5, snr_gate=True)


def _settings():
    out = {}
    for base in ("hh", "fus"):
        d = dict(D, base=base)
        if base == "fus":
            d["stretch"] = ("fixed", 0.0, 1.0)
        b = base
        out[f"{b}_D"] = d
        for s in (1, 2, 3):
            out[f"{b}_gauss{s}"] = dict(d, smooth=("gauss", s))
        for s in (3, 5):
            out[f"{b}_box{s}"] = dict(d, smooth=("box", s))
        out[f"{b}_noclahe"] = dict(d, clahe=None)
        out[f"{b}_clip1"] = dict(d, clahe=(1.0, 78))
        out[f"{b}_clip4"] = dict(d, clahe=(4.0, 78))
        out[f"{b}_tile32"] = dict(d, clahe=(2.0, 32))
        out[f"{b}_tile160"] = dict(d, clahe=(2.0, 160))
        if base == "hh":
            out["hh_narrow"] = dict(d, stretch=("fixed", -28.0, -8.0))
        out[f"{b}_pct1"] = dict(d, stretch=("pct", 1.0, 99.0))
        out[f"{b}_pct2"] = dict(d, stretch=("pct", 2.0, 98.0))
        out[f"{b}_gauss2_clip4"] = dict(d, smooth=("gauss", 2), clahe=(4.0, 78))
        out[f"{b}_gauss2_noclahe"] = dict(d, smooth=("gauss", 2), clahe=None)
        out[f"{b}_gauss1_tile160"] = dict(d, smooth=("gauss", 1), clahe=(2.0, 160))
        if base == "fus":
            out["fus_hv03"] = dict(d, hv_max=0.3)
            out["fus_hv07"] = dict(d, hv_max=0.7)
            out["fus_nogate"] = dict(d, snr_gate=False)
            # T3b follow-up (8 Dec): fixed (ungated) HV weight won; map the weight and combine with sigma-1 smoothing.
            out["fus_nogate_hv03"] = dict(d, snr_gate=False, hv_max=0.3)
            out["fus_nogate_hv07"] = dict(d, snr_gate=False, hv_max=0.7)
            out["fus_nogate_hv10"] = dict(d, snr_gate=False, hv_max=1.0)
            out["fus_nogate_gauss1"] = dict(d, snr_gate=False, smooth=("gauss", 1))
            out["fus_nogate_hv07_gauss1"] = dict(d, snr_gate=False, hv_max=0.7, smooth=("gauss", 1))
            out["fus_nogate_gauss1_tile160"] = dict(d, snr_gate=False, smooth=("gauss", 1), clahe=(2.0, 160))
            out["fus_nogate_hv03_gauss1"] = dict(d, snr_gate=False, hv_max=0.3, smooth=("gauss", 1))
    # T7 (untrained score-level HH+HV fusion inside the matcher, t7_fused.py): channel a = HH render, b = HV render,
    # coarse similarity = w * sim(a) + (1 - w) * sim(b); fine refinement on a.
    out["hv_gauss1_tile160"] = dict(D, base="fus", stretch=("fixed", 0.0, 1.0), snr_gate=False, hv_max=1.0,
                                    smooth=("gauss", 1), clahe=(2.0, 160))
    for w in (1.0, 0.7, 0.5, 0.3):
        out[f"t7_w{int(round(w * 10)):02d}"] = dict(t7=w, a="hh_D", b="fus_nogate_hv10")
    out["t7s_w05"] = dict(t7=0.5, a="hh_gauss1_tile160", b="hv_gauss1_tile160")
    out["t7s_w07"] = dict(t7=0.7, a="hh_gauss1_tile160", b="hv_gauss1_tile160")
    out["t7max"] = dict(t7=0.5, mode="max", a="hh_D", b="fus_nogate_hv10")
    out["t7smax"] = dict(t7=0.5, mode="max", a="hh_gauss1_tile160", b="hv_gauss1_tile160")
    out["adapter_init"] = dict(prerendered=True)   # train_adapter.py render: untrained 0.5/0.5 adapter
    out["adapter_v1"] = dict(prerendered=True)     # trained adapter
    out["adapter_init1"] = dict(prerendered=True)  # ADAPTER_SET=1: untrained mix of the best blend's sigma-1 channels
    out["adapter_v2"] = dict(prerendered=True)     # trained on those channels
    out["ref_hh_ia"] = dict(ref="hh_ia")
    out["ref_hhhv_snr"] = dict(ref="hhhv_snr")
    out["ref_vae"] = dict(ref="vae")              # current production input, same pairs and harness
    out["ref_vae_hvtex"] = dict(ref="vae_hvtex")
    if WINDOW != "aug":
        out = {k: v for k, v in out.items() if k in WINTER_SETTINGS}
    return out


SETTINGS = _settings()


# ---------------------------------------------------------------------------------------------------- selection
def _pair_files(run):
    return sorted((EXP / "runs" / run / "work/pair-products/primary").glob("*.json"))


def cmd_select(_):
    T3.mkdir(exist_ok=True)
    chosen = []
    for aoi, k in AOIS.items():
        cover = {}
        for arm in SELECT_ARMS:
            for m in _pair_files(f"{WINDOW}-{aoi}-{arm}"):
                meta = json.loads(m.read_text())
                avail = np.load(m.with_suffix(".npz"))["available"]
                cover.setdefault(meta["pair_id"], [meta, []])[1].append(float(avail.mean()) if avail.size else 0.0)
        rows = sorted(((np.mean(c), meta) for meta, c in cover.values() if len(c) == len(SELECT_ARMS) and np.mean(c) >= MIN_COVER),
                      key=lambda r: (r[0], r[1]["pair_id"]))
        idx = np.unique(np.round(np.linspace(0, len(rows) - 1, k)).astype(int))   # evenly over the coverage ranks
        for i in idx:
            c, meta = rows[i]
            chosen.append(dict(aoi=aoi, pair_id=meta["pair_id"], source=meta["source_image_id"],
                               target=meta["target_image_id"], mean_coverage=round(float(c), 4)))
        passes = sorted({p for r in chosen if r["aoi"] == aoi for p in (r["source"], r["target"])})
        (T3 / f"passes_{aoi}.txt").write_text("".join(f"{p.split('_')[0]} {p.split('_')[6]}\n" for p in passes))
        print(f"{aoi}: {len(rows)} common pairs, chose {len(idx)}, {len(passes)} passes")
    (T3 / "pairs.json").write_text(json.dumps(chosen, indent=1))
    for r in chosen:
        print(f"  {r['aoi']:24s} cover {r['mean_coverage']:.3f}  {r['source'][17:32]} -> {r['target'][17:32]}")


def cmd_cache(_):
    pairs = json.loads((T3 / "pairs.json").read_text())
    n = 0
    for r in pairs:
        for p in (r["source"], r["target"]):
            for arm in ("hh_ia_noclahe", "hvtex_ia_noclahe"):
                src = EXP / "passes" / WINDOW / r["aoi"] / arm / f"{p}.tiff"
                dst = T3 / "cache" / arm / f"{p}.tiff"
                if dst.exists():
                    continue
                if not src.exists():
                    print("missing", src); continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(src, dst); n += 1
    print(f"linked {n} files into {T3 / 'cache'}")


# ---------------------------------------------------------------------------------------------------- rendering
def _read(path):
    import rasterio
    with rasterio.open(path) as ds:
        return ds.read(1), ds.read(2), ds.profile


def _smooth(x, valid, spec):
    from scipy import ndimage as ndi
    if spec is None:
        return x
    kind, size = spec
    f = (lambda a: ndi.gaussian_filter(a, size)) if kind == "gauss" else (lambda a: ndi.uniform_filter(a, size))
    w = valid.astype(np.float32)
    num, den = f(np.where(valid, x, 0.0).astype(np.float32)), f(w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(valid, num / np.maximum(den, 1e-6), np.nan)


def _clahe(img, valid, spec):
    import cv2
    if spec is None:
        return img
    clip, tile_px = spec
    grid = (max(1, round(img.shape[1] / tile_px)), max(1, round(img.shape[0] / tile_px)))
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid).apply(img)
    return np.where(valid, out, 0).astype(np.uint8)


def render_pass(task):
    import rasterio
    from scipy import ndimage as ndi
    name, setting, aoi, pass_id, out = task
    s = SETTINGS[setting]
    if out.exists():
        return
    if s.get("prerendered"):
        raise FileNotFoundError(f"{out} must be rendered first (train_adapter.py render)")
    out.parent.mkdir(parents=True, exist_ok=True)
    if "ref" in s:
        os.link(EXP / "passes" / WINDOW / aoi / s["ref"] / f"{pass_id}.tiff", out)
        return
    code, mask, profile = _read(T3 / "cache/hh_ia_noclahe" / f"{pass_id}.tiff")
    valid = mask < 3
    hh = np.where(valid, HH_CODE[0] + code.astype(np.float32) * (HH_CODE[1] - HH_CODE[0]) / 255.0, np.nan)
    hh = _smooth(hh, valid, s["smooth"])
    if s["base"] == "hh":
        x = hh
    else:
        hv_code, hv_mask, _ = _read(T3 / "cache/hvtex_ia_noclahe" / f"{pass_id}.tiff")
        if hv_code.shape != code.shape:
            raise ValueError(f"hh/hv grids differ for {pass_id}")
        hv = np.where(valid, HV_CODE[0] + hv_code.astype(np.float32) * (HV_CODE[1] - HV_CODE[0]) / 255.0, np.nan)
        hv_s = _smooth(hv, valid, s["smooth"])
        a_ = np.clip((hh - HH_CODE[0]) / (HH_CODE[1] - HH_CODE[0]), 0, 1)
        b_ = np.clip((hv_s - HV_CODE[0]) / (HV_CODE[1] - HV_CODE[0]), 0, 1)
        if s["snr_gate"]:
            g = ndi.gaussian_filter(np.nan_to_num(hv, nan=HV_FLOOR_DB - HV_RAMP_DB).astype(np.float32), 4)
            w = s["hv_max"] * np.clip((g - HV_FLOOR_DB) / HV_RAMP_DB, 0, 1)
        else:
            w = np.full(hh.shape, s["hv_max"], np.float32)
        x = np.where(valid, (1 - w) * a_ + w * np.nan_to_num(b_, nan=0.0), np.nan)
    kind, lo, hi = s["stretch"]
    if kind == "pct":
        lo, hi = np.nanpercentile(x[valid], [lo, hi])
    img = np.where(valid, np.clip((np.nan_to_num(x, nan=lo) - lo) * 255.0 / (hi - lo), 0, 255), 0).astype(np.uint8)
    img = _clahe(img, valid, s["clahe"])
    tmp = out.with_suffix(".tmp.tiff")
    profile.update(compress="deflate")
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(img, 1); dst.write(mask, 2)
    os.replace(tmp, out)


def _render_tasks(setting, pairs):
    seen, tasks = set(), []
    s = SETTINGS[setting]
    for r in pairs:
        for p in (r["source"], r["target"]):
            if p not in seen:
                seen.add(p)
                if "t7" in s:
                    tasks.append((setting, s["a"], r["aoi"], p, T3 / "render" / setting / "hh" / f"{p}.tiff"))
                    tasks.append((setting, s["b"], r["aoi"], p, T3 / "render" / setting / "hv" / f"{p}.tiff"))
                else:
                    tasks.append((setting, setting, r["aoi"], p, T3 / "render" / setting / f"{p}.tiff"))
    return tasks


# ---------------------------------------------------------------------------------------------------- matching
def _job_key(pair_id, direction):
    return hashlib.sha1(pair_id.encode()).hexdigest()[:12] + "_" + direction


def _aoi_edges(aoi):
    cases = json.loads((EXP / "code/cases.json").read_text())
    a = next(x for x in cases["aois"] if x["id"] == aoi)
    (cx, cy), h = a["centre_km"], a["size_km"] / 2
    return (np.arange(cx - h, cx + h + 1e-6, CELL_KM) * 1e3, np.arange(cy - h, cy + h + 1e-6, CELL_KM) * 1e3)


def _worker(rank, jobs, done):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    from limosat.catalog import ImagePair, load_catalogue
    from limosat.config import load_config
    from limosat.efficientloftr import EfficientLoFTR
    from limosat.pairs import PairProcessor

    @dataclass(frozen=True)
    class ReversedPair(ImagePair):
        def __post_init__(self):
            pass

        @property
        def elapsed_seconds(self):
            return abs((self.target.time_utc - self.source.time_utc).total_seconds())

    config = load_config(EXP / "runs" / CONFIG_RUN / "control/config.json")
    base_matcher = EfficientLoFTR(config.matcher)
    processor = PairProcessor(config, base_matcher)
    from t7_fused import FusedLoFTR, install_patch
    install_patch()   # only affects passes rendered under .../<setting>/hh/ (T7 settings)
    fused = {}
    records = {}
    for aoi in AOIS:
        for rec in load_catalogue(EXP / "runs" / f"{WINDOW}-{aoi}-hh_ia/control/catalogue.json").records:
            records[rec.image_id] = rec
    edges = {aoi: _aoi_edges(aoi) for aoi in AOIS}
    while True:
        job = jobs.get()
        if job is None:
            return
        setting, r, direction, out = job
        t0 = time.time()
        try:
            a, b = (r["source"], r["target"]) if direction == "fw" else (r["target"], r["source"])
            sub = T3 / "render" / setting
            proc = processor
            if "t7" in SETTINGS[setting]:
                sub = sub / "hh"
                key = (SETTINGS[setting]["t7"], SETTINGS[setting].get("mode", "sum"))
                if key not in fused:
                    fused[key] = PairProcessor(config, FusedLoFTR(base_matcher, *key))
                proc = fused[key]
            src = replace(records[a], path=sub / f"{a}.tiff")
            tgt = replace(records[b], path=sub / f"{b}.tiff")
            pair = ImagePair(src, tgt) if direction == "fw" else ReversedPair(src, tgt)
            res = proc.process(pair)
            f, m = res.field, res.matches
            ex, ey = edges[r["aoi"]]
            cells = np.histogram2d(m.source_xy_m[:, 0], m.source_xy_m[:, 1], [ex, ey])[0].T.astype(np.uint16)
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, source_xy_m=f.source_xy_m.astype(np.float32),
                                displacement_m=f.displacement_m.astype(np.float32), available=f.available,
                                grid_row=f.grid_row, grid_column=f.grid_column, match_cells=cells,
                                match_count=len(m.score), seconds=time.time() - t0, matcher_calls=res.matcher_calls)
            os.replace(tmp, out)
            done.put((setting, out.name, "ok", time.time() - t0))
        except Exception as error:  # a failed pair is recorded, not retried
            out.with_suffix(".failed").write_text(repr(error))
            done.put((setting, out.name, f"failed: {error!r}", time.time() - t0))


def cmd_run(a):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    pairs = json.loads((T3 / "pairs.json").read_text())
    if a.max_pairs:   # smoke test: the first pairs only (their results are kept and reused)
        pairs = pairs[:a.max_pairs]
    names = a.only.split(",") if a.only else list(SETTINGS)
    ctx = mp.get_context("spawn")
    jobs, done = ctx.Queue(), ctx.Queue()
    workers = [ctx.Process(target=_worker, args=(k, jobs, done)) for k in range(a.workers)]
    for w in workers:
        w.start()
    log = open(T3 / "run.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True); log.write(line + "\n"); log.flush()

    pending, ahead = {}, []
    todo = []
    for name in names:
        outs = [(r, d, T3 / "results" / name / f"{_job_key(r['pair_id'], d)}.npz") for r in pairs for d in ("fw", "bw")]
        outs = [o for o in outs if not o[2].exists() and not o[2].with_suffix(".failed").exists()]
        if outs:
            todo.append((name, outs))
    say(f"start: {len(todo)} settings to do, {sum(len(o) for _, o in todo)} pair runs, {a.workers} workers")
    try:
        _run_loop(todo, pairs, jobs, done, say)
    finally:   # an exception in the main loop (e.g. disk quota) must not leave the GPU workers waiting forever
        for w in workers:
            if w.is_alive():
                w.terminate()
    say("all settings done")


def _run_loop(todo, pairs, jobs, done, say):
    from concurrent.futures import ProcessPoolExecutor
    pending = {}
    with ProcessPoolExecutor(8) as pool:
        it = iter(todo)
        t_start = time.time()
        while True:
            while len(pending) < 2:   # keep at most two settings rendered and in flight
                nxt = next(it, None)
                if nxt is None:
                    break
                name, outs = nxt
                t0 = time.time()
                list(pool.map(render_pass, _render_tasks(name, pairs)))
                (T3 / "results" / name).mkdir(parents=True, exist_ok=True)
                for r, d, out in outs:
                    jobs.put((name, r, d, out))
                pending[name] = len(outs)
                say(f"{name}: rendered in {time.time() - t0:.0f} s, {len(outs)} pair runs queued")
            if not pending:
                break
            setting, fname, status, secs = done.get()
            if status != "ok":
                say(f"{setting} {fname} {status}")
            pending[setting] -= 1
            if pending[setting] == 0:
                del pending[setting]
                shutil.rmtree(T3 / "render" / setting, ignore_errors=True)
                say(f"{setting}: done ({(time.time() - t_start) / 60:.1f} min since start)")


def cmd_render(a):
    pairs = json.loads((T3 / "pairs.json").read_text())
    for t in _render_tasks(a.setting, pairs):
        render_pass(t)
    print(T3 / "render" / a.setting)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select"); sub.add_parser("cache"); sub.add_parser("list")
    r = sub.add_parser("run"); r.add_argument("--workers", type=int, default=4); r.add_argument("--only"); r.add_argument("--max-pairs", type=int)
    rr = sub.add_parser("render"); rr.add_argument("setting")
    a = p.parse_args()
    if a.cmd == "list":
        for k, v in SETTINGS.items():
            print(k, v)
        print(len(SETTINGS), "settings")
        return
    {"select": cmd_select, "cache": cmd_cache, "run": cmd_run, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
