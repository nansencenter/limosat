"""Preprocessing experiment, steps 1+2 streamed for one AOI-window (CPU, Vega): make every arm for a batch of whole
passes, stitch those passes for every arm, delete the batch's frame images, repeat. Peak disk is one batch of frames
(~250 MB per frame for 7 arms) plus the AOI passes, instead of every frame of the window.

Resumable: passes that already have a sidecar for every arm are skipped.
Usage (rank5 env): python stream_aoi.py CASES_JSON WINDOW AOI [--batch-frames 24] [--workers 16] [--arms a,b,...]
       [--passes FILE]   (only these passes: lines "S1B 022741" = platform, absolute orbit)"""
import argparse, json, os, re, subprocess, time
from pathlib import Path

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
HERE = Path(__file__).resolve().parent
ID = re.compile(r"^(S1[A-D])_EW_GRD._1S.._\d{8}T\d{6}_\d{8}T\d{6}_(\d{6})_")
DEFAULT_ARMS = "vae,vae_hvtex,hh,hh_ia,hh_ia_noclahe,hh_ia_lee,hvtex_ia"


def scene_of(raw):
    return Path(raw).name.removesuffix(".zip").removesuffix(".SAFE")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cases"); p.add_argument("window"); p.add_argument("aoi")
    p.add_argument("--batch-frames", type=int, default=24)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--arms", default=DEFAULT_ARMS)
    p.add_argument("--passes")
    a = p.parse_args()
    arms = a.arms.split(",")
    frames = json.loads((EXP / "lists" / f"frames_{a.window}.json").read_text())[a.aoi]
    passes = {}
    for raw in sorted(frames):
        m = ID.match(scene_of(raw))
        passes.setdefault((m.group(1), m.group(2)), []).append(raw)
    if a.passes:
        wanted = {tuple(line.split()) for line in Path(a.passes).read_text().splitlines() if line.strip()}
        passes = {k: v for k, v in passes.items() if k in wanted}
        frames = [raw for v in passes.values() for raw in v]

    def done(key):
        return all(any((EXP / "passes" / a.window / a.aoi / arm).glob(f"{key[0]}_*_{key[1]}_*.json")) for arm in arms)

    todo = [(k, v) for k, v in sorted(passes.items()) if not done(k)]
    batches, current = [], []
    for _, raws in todo:
        if current and len(current) + len(raws) > a.batch_frames:
            batches.append(current); current = []
        current += raws
    if current:
        batches.append(current)
    print(f"{a.window} {a.aoi}: {len(passes)} passes, {len(todo)} to do, {len(frames)} frames, "
          f"{len(batches)} batches", flush=True)
    frame_root = EXP / "frames" / a.window
    env = dict(os.environ, PYTHONPATH=f"{os.environ['LIMOSAT_SRC']}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"))
    for k, batch in enumerate(batches):
        t0 = time.time()
        listing = EXP / "lists" / f"batch_{a.window}_{a.aoi}.txt"
        listing.write_text("\n".join(batch) + "\n")
        subprocess.run(["bash", "-c", f'source "{HERE}/env_vega.sh"; preproc "{HERE}/make_arms.py" "{frame_root}" '
                        f'"{listing}" --workers {a.workers} --arms {a.arms}'], check=True)
        t1 = time.time()
        for arm in arms:
            subprocess.run([os.environ["LIMOSAT_PY"], str(HERE / "stitch_aoi.py"), str(a.cases), a.window, arm,
                            "--aoi", a.aoi, "--workers", "8"], check=True, env=env)
        for raw in batch:
            for arm in arms:
                (frame_root / arm / f"{scene_of(raw)}.tiff").unlink(missing_ok=True)
        print(f"batch {k + 1}/{len(batches)}: {len(batch)} frames, arms {t1 - t0:.0f} s, "
              f"stitch {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
