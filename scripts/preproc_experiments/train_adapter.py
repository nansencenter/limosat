"""Primitive training: a tiny HH+HV input adapter in front of a frozen EfficientLoFTR (overnight 8-9 Dec).

The adapter turns two CLAHE'd channels (HH = T3 setting hh_D, HV = fus_nogate_hv10, rendered per pass by render_arm.py
as arms t_hh / t_hv) into the one grayscale image the matcher reads:
    out = clip(0.5*hh + 0.5*hv + r(hh, hv), 0, 1),  r = 3 conv3x3 layers (2->16->16->1), last layer zero-initialised
so the untrained adapter is a fixed 0.5/0.5 mix (setting adapter_init) and training learns a local correction
(~2.7k parameters; ELoFTR stays frozen).

Labels without buoys: consensus drift on the summer runs (nodes available in >= 3 of vae, hhhv_snr, vae_hvtex, hh_ia,
hh_ia_noclahe that agree within 300 m), interpolated to the 640 m coarse cells of 512 px tiles. The loss is
ELoFTR's coarse objective: -log of the dual-softmax confidence at the labelled target cell. The 20 T3 pairs are
excluded from training and used for the evaluation (t3_sweep.py settings adapter_init / adapter_v1).

Subcommands (rank5 env, PYTHONPATH=$LIMOSAT_SRC):
  prep    build tiles + labels -> $EXP/train/tiles_{train,val}.npz
  train   [--steps 3000] train, keep the best on validation -> $EXP/train/adapter_v1.pt; log $EXP/train/train.log
  render  write adapter_init and adapter_v1 renders of the T3 passes into $EXP/t3/render/<setting>/
"""
import argparse, hashlib, json, os, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
TR = EXP / "train"
AOIS = ("R2-north-greenland-pack", "P1-fram", "P4-nansen-barents")
ARMS = ("vae", "hhhv_snr", "vae_hvtex", "hh_ia", "hh_ia_noclahe")
P, PX, CELL = 512, 80.0, 8
AGREE_M, MIN_ARMS, NEAR_M = 300.0, 3, 4000.0
TILES_PER_PAIR = 8
# ADAPTER_SET="1": channels t_hh1 / t_hv1 (hh_gauss1_tile160 / hv_gauss1_tile160, i.e. the best blend's inputs) and
# tiles_*1.npz; default "": t_hh / t_hv (hh_D / fus_nogate_hv10).
SET = os.environ.get("ADAPTER_SET", "")
CH_HH, CH_HV = f"t_hh{SET}", f"t_hv{SET}"


def _pairs(aoi, arm):
    d = EXP / "runs" / f"aug-{aoi}-{arm}" / "work/pair-products/primary"
    out = {}
    for m in d.glob("*.json"):
        meta = json.loads(m.read_text())
        out[meta["pair_id"]] = (meta, m.with_suffix(".npz"))
    return out


def consensus(aoi):
    per_arm = {arm: _pairs(aoi, arm) for arm in ARMS}
    common = set.intersection(*(set(p) for p in per_arm.values()))
    for pid in sorted(common):
        meta = per_arm["vae"][pid][0]
        fields = [np.load(per_arm[arm][pid][1]) for arm in ARMS]
        xy = fields[0]["source_xy_m"]
        if any(f["source_xy_m"].shape != xy.shape for f in fields):
            continue
        av = np.stack([f["available"] for f in fields])
        d = np.stack([f["displacement_m"] for f in fields])          # arms x nodes x 2
        d = np.where(av[..., None], d, np.nan)
        med = np.nanmedian(d, axis=0)
        dev = np.linalg.norm(d - med[None], axis=2)
        ok = (av.sum(0) >= MIN_ARMS) & (np.nanmax(np.where(av, dev, 0), axis=0) < AGREE_M)
        if ok.sum() >= 40:
            yield pid, meta, xy[ok], med[ok]


def _pass_path(aoi, arm, image_id):
    return EXP / "passes" / "aug" / aoi / arm / f"{image_id}.tiff"


def cmd_prep(a):
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    from limosat.imagery import north_up_patch
    test = {r["pair_id"] for r in json.loads((EXP / "t3/pairs.json").read_text())}
    rng = np.random.default_rng(0)
    TR.mkdir(exist_ok=True)
    sets = {"train": [], "val": []}
    half = (P - 1) / 2.0
    cc = np.arange(P // CELL) * CELL + (CELL - 1) / 2.0                 # coarse cell centres, px
    ccol, crow = np.meshgrid(cc, cc)
    for aoi in AOIS:
        n_pairs = 0
        for pid, meta, xy, disp in consensus(aoi):
            if pid in test:
                continue
            split = "val" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 10 == 0 else "train"
            src, tgt = meta["source_image_id"], meta["target_image_id"]
            paths = {k: _pass_path(aoi, k, src) for k in (CH_HH, CH_HV)}
            tpaths = {k: _pass_path(aoi, k, tgt) for k in (CH_HH, CH_HV)}
            if not all(p.exists() for p in list(paths.values()) + list(tpaths.values())):
                continue
            interp = LinearNDInterpolator(xy, disp)
            tree = cKDTree(xy)
            dense = np.array([len(v) for v in tree.query_ball_point(xy, 18000.0)])
            cand = np.flatnonzero(dense >= 40)
            if cand.size == 0:
                continue
            for k in rng.choice(cand, min(TILES_PER_PAIR, cand.size), replace=False):
                c = tuple(xy[k])
                shift = np.nanmedian(disp[tree.query_ball_point(xy[k], 18000.0)], axis=0)
                tc = (c[0] + shift[0], c[1] + shift[1])
                sx = c[0] + (ccol - half) * PX; sy = c[1] - (crow - half) * PX
                d = interp(np.c_[sx.ravel(), sy.ravel()])
                near = tree.query(np.c_[sx.ravel(), sy.ravel()])[0] <= NEAR_M
                tx, ty = sx.ravel() + d[:, 0], sy.ravel() + d[:, 1]
                tcol = (tx - tc[0]) / PX + half; trow = (tc[1] - ty) / PX + half
                good = near & np.isfinite(tcol) & (tcol >= 0) & (tcol < P) & (trow >= 0) & (trow < P)
                imgs, valids = [], []
                for path, centre in ((paths[CH_HH], c), (paths[CH_HV], c), (tpaths[CH_HH], tc), (tpaths[CH_HV], tc)):
                    im, va = north_up_patch(path, centre, P, PX)
                    imgs.append(im.astype(np.uint8)); valids.append(va)
                vs = valids[0][crow.astype(int).ravel(), ccol.astype(int).ravel()]
                ti = np.clip(np.nan_to_num(trow), 0, P - 1).astype(int)
                tj = np.clip(np.nan_to_num(tcol), 0, P - 1).astype(int)
                vt = valids[2][ti, tj]
                good &= vs & vt
                if good.sum() < 50:
                    continue
                i_idx = np.flatnonzero(good)
                j_idx = (ti[good] // CELL) * (P // CELL) + (tj[good] // CELL)
                sets[split].append(dict(img=np.stack(imgs), i=i_idx.astype(np.int32), j=j_idx.astype(np.int32)))
            n_pairs += 1
        print(f"{aoi}: {n_pairs} pairs used; tiles so far train {len(sets['train'])}, val {len(sets['val'])}", flush=True)
    for split, rows in sets.items():
        if not rows:
            continue
        img = np.stack([r["img"] for r in rows])
        lens = np.array([len(r["i"]) for r in rows])
        np.savez(TR / f"tiles_{split}{SET}.npz", img=img, i=np.concatenate([r["i"] for r in rows]),
                 j=np.concatenate([r["j"] for r in rows]), lens=lens)
        print(f"{split}: {len(rows)} tiles, {lens.sum()} labelled cells, {img.nbytes / 1e9:.2f} GB")


class Adapter:
    """Built lazily so the module imports without torch."""

    @staticmethod
    def make():
        import torch
        from torch import nn

        class _A(nn.Module):
            def __init__(self):
                super().__init__()
                self.r = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1),
                                       nn.GELU(), nn.Conv2d(16, 1, 3, padding=1))
                nn.init.zeros_(self.r[-1].weight); nn.init.zeros_(self.r[-1].bias)

            def forward(self, hh, hv):
                return torch.clamp(0.5 * hh + 0.5 * hv + self.r(torch.cat((hh, hv), 1)), 0.0, 1.0)
        return _A()


def _matcher():
    from limosat.config import load_config
    from limosat.efficientloftr import EfficientLoFTR
    config = load_config(EXP / "runs" / "aug-R2-north-greenland-pack-hh_ia/control/config.json")
    m = EfficientLoFTR(replace(config.matcher, prefix_cuda_graph=False))
    for p in m.model.parameters():
        p.requires_grad_(False)
    m.model.eval()
    return m


def _loss(model, adapter, batch, device):
    import torch
    import torch.nn.functional as F
    img = torch.from_numpy(batch["img"]).to(device, torch.float32) / 255.0      # B x 4 x P x P
    b = img.shape[0]
    a0 = adapter(img[:, 0:1], img[:, 1:2]); a1 = adapter(img[:, 2:3], img[:, 3:4])
    feats = model.backbone(torch.cat((a0, a1), 0))
    c0, c1 = feats["feats_c"].split(b)
    c0, c1 = model.loftr_coarse(c0, c1)
    c0 = c0.flatten(2).transpose(1, 2); c1 = c1.flatten(2).transpose(1, 2)
    C = c0.shape[-1]
    sim = torch.einsum("nlc,nsc->nls", c0 / C ** 0.5, c1 / C ** 0.5) / model.coarse_matching.temperature
    logc = F.log_softmax(sim, 1) + F.log_softmax(sim, 2)
    losses, hits = [], []
    for k in range(b):
        i, j = batch["i"][k], batch["j"][k]
        lk = logc[k][torch.as_tensor(i, device=device), torch.as_tensor(j, device=device)]
        losses.append(-lk.mean())
        hits.append((logc[k][torch.as_tensor(i, device=device)].argmax(1).cpu().numpy() == j).mean())
    return torch.stack(losses).mean(), float(np.mean(hits))


def _batches(npz, rng, size, shuffle=True):
    starts = np.r_[0, np.cumsum(npz["lens"])]
    order = rng.permutation(len(npz["lens"])) if shuffle else np.arange(len(npz["lens"]))
    for s in range(0, len(order) - size + 1 if shuffle else len(order), size):
        idx = order[s:s + size]
        yield dict(img=npz["img"][idx], i=[npz["i"][starts[k]:starts[k + 1]] for k in idx],
                   j=[npz["j"][starts[k]:starts[k + 1]] for k in idx])


def cmd_train(a):
    import torch
    rng = np.random.default_rng(1)
    train = dict(np.load(TR / f"tiles_train{SET}.npz")); val = dict(np.load(TR / f"tiles_val{SET}.npz"))
    m = _matcher(); device = m.device
    adapter = Adapter.make().to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=a.lr, weight_decay=1e-4)
    log = open(TR / "train.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    def evaluate():
        adapter.eval(); ls, hs = [], []
        with torch.no_grad():
            for bt in _batches(val, rng, 2, shuffle=False):
                l, h = _loss(m.model, adapter, bt, device); ls.append(float(l)); hs.append(h)
        adapter.train(); return float(np.mean(ls)), float(np.mean(hs))

    best = evaluate(); say(f"init: val loss {best[0]:.4f}, val hit {best[1]:.3f} ({len(train['lens'])} train tiles)")
    torch.save(adapter.state_dict(), TR / f"adapter_init{SET}.pt")
    torch.save(adapter.state_dict(), TR / f"{a.out}.pt")
    step, bad = 0, 0
    while step < a.steps and bad < 6:
        for bt in _batches(train, rng, 2):
            l, h = _loss(m.model, adapter, bt, device)
            opt.zero_grad(); l.backward(); opt.step(); step += 1
            if step % 250 == 0:
                v = evaluate()
                improved = v[0] < best[0] - 1e-4
                say(f"step {step}: train loss {float(l):.4f}, val loss {v[0]:.4f}, val hit {v[1]:.3f}"
                    + ("  * best" if improved else ""))
                if improved:
                    best, bad = v, 0; torch.save(adapter.state_dict(), TR / f"{a.out}.pt")
                else:
                    bad += 1
            if step >= a.steps or bad >= 6:
                break
    say(f"done at step {step}: best val loss {best[0]:.4f}, hit {best[1]:.3f}")


def _render_one(adapter, device, aoi, pid, out):
    import rasterio
    import torch
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(_pass_path(aoi, CH_HH, pid)) as ds:
        hh, mask, profile = ds.read(1), ds.read(2), ds.profile
    with rasterio.open(_pass_path(aoi, CH_HV, pid)) as ds:
        hv = ds.read(1)
    res = np.zeros_like(hh)
    with torch.no_grad():
        for r0 in range(0, hh.shape[0], 1024):
            lo, hi = max(r0 - 8, 0), min(r0 + 1024 + 8, hh.shape[0])
            t = lambda x: torch.from_numpy(x[lo:hi].astype(np.float32) / 255.0)[None, None].to(device)
            y = adapter(t(hh), t(hv))[0, 0].cpu().numpy()
            n = min(1024, hh.shape[0] - r0)
            res[r0:r0 + n] = np.round(y[r0 - lo:r0 - lo + n] * 255)
    res[(hh == 0) & (hv == 0)] = 0
    profile.update(compress="deflate")
    with rasterio.open(out, "w", **profile) as dst:
        dst.write(res.astype(np.uint8), 1); dst.write(mask, 2)


def _load(name, device):
    import torch
    adapter = Adapter.make().to(device)
    adapter.load_state_dict(torch.load(TR / f"{name}.pt", map_location=device)); adapter.eval()
    return adapter


def cmd_render(a):
    import torch
    pairs = json.loads((EXP / "t3/pairs.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in a.names.split(","):
        adapter = _load(name, device)
        done = set()
        for r in pairs:
            for pid in (r["source"], r["target"]):
                if pid not in done:
                    done.add(pid)
                    _render_one(adapter, device, r["aoi"], pid, EXP / "t3/render" / name / f"{pid}.tiff")
        print(name, len(done), "passes rendered")


def cmd_arm(a):
    """Render an adapter as a full arm (every summer pass) with sidecars, for run_arm.sh."""
    import torch
    from render_arm import _sidecar
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = _load(a.name, device)
    for aoi in AOIS:
        base = EXP / "passes" / "aug" / aoi
        pids = sorted(f.stem for f in (base / CH_HH).glob("*.tiff") if (base / CH_HV / f.name).exists())
        for pid in pids:
            out = base / a.name / f"{pid}.tiff"
            if not out.exists():
                _render_one(adapter, device, aoi, pid, out)
            _sidecar(base, a.name, pid)
        print(aoi, a.name, len(pids), "passes")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    t = sub.add_parser("train"); t.add_argument("--steps", type=int, default=3000); t.add_argument("--lr", type=float, default=1e-3)
    r = sub.add_parser("render"); r.add_argument("--names", default="adapter_init,adapter_v1")
    r2 = sub.add_parser("arm"); r2.add_argument("name")
    t.add_argument("--out", default="adapter_v1")
    a = p.parse_args()
    {"prep": cmd_prep, "train": cmd_train, "render": cmd_render, "arm": cmd_arm}[a.cmd](a)


if __name__ == "__main__":
    main()
