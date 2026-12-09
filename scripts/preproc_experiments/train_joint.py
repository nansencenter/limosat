"""Joint training of a learned HH/HV input layer and ELoFTR (LoRA on the coarse attention), with the frozen-matcher
input layer as control. Trained-adapter plan step 6 (9-10 Dec 2026).

Input layer: reads three channels per pass and writes the grayscale image the matcher sees
    out = clip(fx + r(hh, hv, fx), 0, 1)
  hh = hh_ia_noclahe (IA-corrected HH dB, -33..-5 dB), hv = hvtex_ia_noclahe (IA-corrected denoised HV, -40..-16 dB),
  fx = fixmix_pf (the committed recipe). r = conv3x3 3->32->32->1 with the last layer zero-initialised, so the untrained
  layer reproduces fixmix exactly and training is free to move away from it (~10k parameters).
Matcher: frozen ("frozen", the control), or LoRA rank 8 on q/k/v/merge of all 8 coarse attention layers ("joint",
  ~130k parameters, B zero-initialised so it also starts at the production model). LoRA is merged into a checkpoint for
  the pipeline runs, so evaluation uses the unchanged limosat code.
Labels: pseudo-labels where two different inputs agree: nodes with an estimate from both vae and fixmix_pf within
  300 m (label = their mean), interpolated to the coarse cells of 512 px tiles. Loss = ELoFTR's coarse objective
  (-log dual-softmax at the labelled cell) + 0.01 * |out - fx| (stay near fixmix unless the matcher gains).
Data: train weeks jun, aug, sep (2020; August minus the 20 T3 test pairs); 10 % of pairs (by hash) for validation;
  jul and oct are held out entirely and used only for the full-pipeline test. Tiles are read on the fly from the pass
  images (no tile store on disk). Augmentation: joint flips/transposes of both images and their labels.

Subcommands (rank5 env, PYTHONPATH=$LIMOSAT_SRC):
  train  --mode frozen|joint --out NAME [--steps 6000]   -> $EXP/train/NAME.pt, log $EXP/train/NAME.log
  render --name NAME --windows jul,oct                    -> passes/<w>/<aoi>/NAME/*.tiff + sidecars
  ckpt   --name NAME                                      -> $EXP/train/NAME_eloftr.ckpt (LoRA merged)"""
import argparse, hashlib, json, os, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
TR = EXP / "train"
AOIS = ("R2-north-greenland-pack", "P1-fram", "P4-nansen-barents")
TRAIN_WINDOWS = tuple(os.environ.get("JOINT_TRAIN_WINDOWS", "jun,aug,sep").split(","))
TEST_WINDOWS = ("jul", "oct")
CH = ("hh_ia_noclahe", "hvtex_ia_noclahe", "fixmix_pf")
P, PX, CELL = 512, 80.0, 8
G = P // CELL
AGREE_M, NEAR_M, TILES_PER_PAIR, MIN_LABELS = 300.0, 4000.0, 6, 50
LORA_RANK, LORA_TARGETS = 8, ("q_proj", "k_proj", "v_proj", "merge")


def _products(run):
    out = {}
    for m in (EXP / "runs" / run / "work/pair-products/primary").glob("*.json"):
        meta = json.loads(m.read_text())
        out[meta["pair_id"]] = (meta, m.with_suffix(".npz"))
    return out


def _pass(window, aoi, ch, pid):
    return EXP / "passes" / window / aoi / ch / f"{pid}.tiff"


def label_pairs(window, aoi, exclude=()):
    a, b = _products(f"{window}-{aoi}-vae"), _products(f"{window}-{aoi}-fixmix_pf")
    for pid in sorted(set(a) & set(b) - set(exclude)):
        meta = a[pid][0]
        if not all(_pass(window, aoi, ch, meta[k]).exists() for ch in CH for k in ("source_image_id", "target_image_id")):
            continue
        da, db = np.load(a[pid][1]), np.load(b[pid][1])
        ra = da["grid_row"].astype(np.int64) * 100000 + da["grid_column"]
        rb = db["grid_row"].astype(np.int64) * 100000 + db["grid_column"]
        _, ia, ib = np.intersect1d(ra, rb, return_indices=True)
        ok = da["available"][ia] & db["available"][ib]
        d1, d2 = da["displacement_m"][ia], db["displacement_m"][ib]
        ok &= np.hypot(*(d1 - d2).T) < AGREE_M
        if ok.sum() >= 40:
            yield pid, meta, da["source_xy_m"][ia][ok], 0.5 * (d1 + d2)[ok]


def build_index():
    """Tile centres for every labelled pair: [(split, window, aoi, src, tgt, centre, target centre, pair index)]."""
    from scipy.spatial import cKDTree
    test = {r["pair_id"] for r in json.loads((EXP / "t3/pairs.json").read_text())}
    rng = np.random.default_rng(0)
    tiles, labels = [], []
    for window in TRAIN_WINDOWS:
        for aoi in AOIS:
            n = 0
            for pid, meta, xy, disp in label_pairs(window, aoi, exclude=test if window == "aug" else ()):
                split = "val" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 10 == 0 else "train"
                tree = cKDTree(xy)
                dense = np.array([len(v) for v in tree.query_ball_point(xy, 18000.0)])
                cand = np.flatnonzero(dense >= 40)
                if cand.size == 0:
                    continue
                k_pair = len(labels)
                labels.append((xy.astype(np.float64), disp.astype(np.float64)))
                for k in rng.choice(cand, min(TILES_PER_PAIR, cand.size), replace=False):
                    shift = np.nanmedian(disp[tree.query_ball_point(xy[k], 18000.0)], axis=0)
                    c = (float(xy[k][0]), float(xy[k][1])); tc = (c[0] + float(shift[0]), c[1] + float(shift[1]))
                    tiles.append((split, window, aoi, meta["source_image_id"], meta["target_image_id"], c, tc, int(k_pair)))
                n += 1
            print(f"{window} {aoi}: {n} labelled pairs", flush=True)
    return tiles, labels


def load_tile(tile, labels, rng=None):
    """Six channels (source hh, hv, fx, target hh, hv, fx) and labelled coarse-cell index pairs, or None."""
    from scipy.interpolate import LinearNDInterpolator
    from scipy.spatial import cKDTree
    from limosat.imagery import north_up_patch
    _, window, aoi, src, tgt, c, tc, k_pair = tile
    xy, disp = labels[k_pair]
    half = (P - 1) / 2.0
    cc = np.arange(G) * CELL + (CELL - 1) / 2.0
    ccol, crow = np.meshgrid(cc, cc)
    sx = c[0] + (ccol - half) * PX; sy = c[1] - (crow - half) * PX
    pts = np.c_[sx.ravel(), sy.ravel()]
    d = LinearNDInterpolator(xy, disp)(pts)
    near = cKDTree(xy).query(pts)[0] <= NEAR_M
    tx, ty = pts[:, 0] + d[:, 0], pts[:, 1] + d[:, 1]
    tcol = (tx - tc[0]) / PX + half; trow = (tc[1] - ty) / PX + half
    good = near & np.isfinite(tcol) & (tcol >= 0) & (tcol < P) & (trow >= 0) & (trow < P)
    imgs, valids = [], []
    for pid, centre in ((src, c), (tgt, tc)):
        for ch in CH:
            im, va = north_up_patch(_pass(window, aoi, ch, pid), centre, P, PX)
            imgs.append(np.asarray(im, np.uint8)); valids.append(va)
    vs = valids[2][crow.astype(int).ravel(), ccol.astype(int).ravel()]
    ti = np.clip(np.nan_to_num(trow), 0, P - 1).astype(int); tj = np.clip(np.nan_to_num(tcol), 0, P - 1).astype(int)
    good &= vs & valids[5][ti, tj]
    if good.sum() < MIN_LABELS:
        return None
    si, sj = np.divmod(np.flatnonzero(good), G)          # source cell row/col
    ri, rj = ti[good] // CELL, tj[good] // CELL          # target cell row/col
    img = np.stack(imgs)
    if rng is not None:                                  # joint flips/transpose of both images and labels
        if rng.random() < 0.5:
            img = img[:, :, ::-1]; sj, rj = G - 1 - sj, G - 1 - rj
        if rng.random() < 0.5:
            img = img[:, ::-1, :]; si, ri = G - 1 - si, G - 1 - ri
        if rng.random() < 0.5:
            img = img.transpose(0, 2, 1); si, sj, ri, rj = sj, si, rj, ri
    return dict(img=np.ascontiguousarray(img), i=(si * G + sj).astype(np.int64), j=(ri * G + rj).astype(np.int64))


def make_input_layer():
    import torch
    from torch import nn

    class InputLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.r = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1),
                                   nn.GELU(), nn.Conv2d(32, 1, 3, padding=1))
            nn.init.zeros_(self.r[-1].weight); nn.init.zeros_(self.r[-1].bias)

        def forward(self, x):                            # x: B x 3 x H x W in 0..1 (hh, hv, fx)
            return torch.clamp(x[:, 2:3] + self.r(x), 0.0, 1.0)
    return InputLayer()


def add_lora(model):
    import torch
    from torch import nn

    class LoRA(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.randn(LORA_RANK, base.in_features, device=base.weight.device) * 0.01)
            self.B = nn.Parameter(torch.zeros(base.out_features, LORA_RANK, device=base.weight.device))

        def forward(self, x):
            return self.base(x) + (x @ self.A.t()) @ self.B.t()

    params = []
    for layer in model.loftr_coarse.layers:
        for name in LORA_TARGETS:
            wrapped = LoRA(getattr(layer, name))
            setattr(layer, name, wrapped)
            params += [wrapped.A, wrapped.B]
    return params


def lora_state(model):
    return {f"{i}.{n}": (getattr(l, n).A.detach().cpu(), getattr(l, n).B.detach().cpu())
            for i, l in enumerate(model.loftr_coarse.layers) for n in LORA_TARGETS if hasattr(getattr(l, n), "A")}


def matcher():
    from limosat.config import load_config
    from limosat.efficientloftr import EfficientLoFTR
    config = load_config(EXP / "runs" / "aug-R2-north-greenland-pack-fixmix_pf/control/config.json")
    m = EfficientLoFTR(replace(config.matcher, prefix_cuda_graph=False))
    for p in m.model.parameters():
        p.requires_grad_(False)
    m.model.eval()
    return m, config


def loss_fn(model, layer, batch, device):
    import torch
    import torch.nn.functional as F
    img = torch.from_numpy(np.stack([b["img"] for b in batch])).to(device, torch.float32) / 255.0   # B x 6 x P x P
    n = img.shape[0]
    x = torch.cat((img[:, 0:3], img[:, 3:6]), 0)
    out = layer(x)
    reg = (out - x[:, 2:3]).abs().mean()
    feats = model.backbone(out)
    c0, c1 = feats["feats_c"].split(n)
    c0, c1 = model.loftr_coarse(c0, c1)
    c0 = c0.flatten(2).transpose(1, 2); c1 = c1.flatten(2).transpose(1, 2)
    C = c0.shape[-1]
    sim = torch.einsum("nlc,nsc->nls", c0 / C ** 0.5, c1 / C ** 0.5) / model.coarse_matching.temperature
    logc = F.log_softmax(sim, 1) + F.log_softmax(sim, 2)
    losses, hits = [], []
    for k, b in enumerate(batch):
        i = torch.as_tensor(b["i"], device=device); j = torch.as_tensor(b["j"], device=device)
        losses.append(-logc[k][i, j].mean())
        hits.append(float((logc[k][i].argmax(1) == j).float().mean()))
    nll = torch.stack(losses).mean()
    return nll + 0.01 * reg, float(nll), float(np.mean(hits))


def cmd_index(a):
    TR.mkdir(exist_ok=True)
    tiles, labels = build_index()
    (TR / "joint_index.json").write_text(json.dumps({"tiles": tiles, "labels": [(x.tolist(), d.tolist()) for x, d in labels]}))
    print(len(tiles), "tiles,", len(labels), "labelled pairs")


def cmd_train(a):
    import torch
    from torch.utils.data import DataLoader, Dataset
    TR.mkdir(exist_ok=True)
    index_path = TR / "joint_index.json"
    if index_path.exists():
        saved = json.loads(index_path.read_text())
        tiles = [tuple(t[:5]) + (tuple(t[5]), tuple(t[6]), t[7]) for t in saved["tiles"]]
        labels = [(np.array(x), np.array(d)) for x, d in saved["labels"]]
    else:
        tiles, labels = build_index()
        index_path.write_text(json.dumps({"tiles": tiles, "labels": [(x.tolist(), d.tolist()) for x, d in labels]}))
    train = [t for t in tiles if t[0] == "train"]; val = [t for t in tiles if t[0] == "val"]
    log = open(TR / f"{a.out}.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    say(f"{a.mode}: {len(train)} train tiles, {len(val)} val tiles, {len(labels)} labelled pairs")

    class DS(Dataset):
        def __len__(self):
            return 10 ** 7

        def __getitem__(self, k):
            rng = np.random.default_rng((k * 7919 + os.getpid()) % 2**32)
            while True:
                t = load_tile(train[rng.integers(len(train))], labels, rng)
                if t is not None:
                    return t

    loader = iter(DataLoader(DS(), batch_size=2, num_workers=6, collate_fn=lambda b: b, persistent_workers=True))
    val_batches = []
    for t in val[:300]:
        r = load_tile(t, labels)
        if r is not None:
            val_batches.append(r)
    val_batches = [val_batches[k:k + 2] for k in range(0, len(val_batches) - 1, 2)]
    m, _ = matcher(); device = m.device
    layer = make_input_layer().to(device)
    groups = [dict(params=layer.parameters(), lr=1e-3)]
    if a.mode == "joint":
        groups.append(dict(params=add_lora(m.model), lr=a.lora_lr))
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    def save(path):
        torch.save({"mode": a.mode, "input_layer": layer.state_dict(),
                    "lora": lora_state(m.model) if a.mode == "joint" else {}}, path)

    def evaluate():
        layer.eval(); ls, hs = [], []
        with torch.no_grad():
            for bt in val_batches:
                _, nll, h = loss_fn(m.model, layer, bt, device); ls.append(nll); hs.append(h)
        layer.train(); return float(np.mean(ls)), float(np.mean(hs))

    best = evaluate(); say(f"init: val nll {best[0]:.4f}, val hit {best[1]:.3f} ({len(val_batches) * 2} val tiles)")
    save(TR / f"{a.out}.pt")
    step, bad, t0 = 0, 0, time.time()
    while step < a.steps and bad < a.patience:
        batch = next(loader)
        loss, nll, h = loss_fn(m.model, layer, batch, device)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 250 == 0:
            v = evaluate()
            improved = v[0] < best[0] - 1e-4
            say(f"step {step}: train nll {nll:.4f}, val nll {v[0]:.4f}, val hit {v[1]:.3f} "
                f"({(time.time() - t0) / step:.2f} s/step)" + ("  * best" if improved else ""))
            if improved:
                best, bad = v, 0; save(TR / f"{a.out}.pt")
            else:
                bad += 1
    say(f"done at step {step}: best val nll {best[0]:.4f}, hit {best[1]:.3f}")


def _load_layer(name, device):
    import torch
    state = torch.load(TR / f"{name}.pt", map_location=device)
    layer = make_input_layer().to(device)
    layer.load_state_dict(state["input_layer"]); layer.eval()
    return layer, state


def cmd_render(a):
    import rasterio
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layer, _ = _load_layer(a.name, device)
    for window in a.windows.split(","):
        for aoi in (a.aois.split(",") if a.aois else AOIS):
            base = EXP / "passes" / window / aoi
            pids = sorted(f.stem for f in (base / CH[0]).glob("*.tiff")
                          if all((base / ch / f.name).exists() for ch in CH[1:]))
            (base / a.name).mkdir(parents=True, exist_ok=True)
            for pid in (pids[:a.limit] if a.limit else pids):
                out = base / a.name / f"{pid}.tiff"
                if not out.exists():
                    # all arms share the 80 m lattice but not the extent (fixmix_pf masks the frame no-data border,
                    # so its footprint and crop are smaller): read hh/hv on the fixmix_pf grid by bounds
                    from rasterio.windows import from_bounds
                    with rasterio.open(base / "fixmix_pf" / f"{pid}.tiff") as ds:
                        fx, mask, profile, bounds = ds.read(1), ds.read(2), ds.profile, ds.bounds
                    chans = []
                    for ch in CH[:2]:
                        with rasterio.open(base / ch / f"{pid}.tiff") as ds:
                            w = from_bounds(*bounds, ds.transform).round_offsets().round_lengths()
                            chans.append(ds.read(1, window=w, boundless=True, fill_value=0, out_shape=fx.shape))
                    chans.append(fx)
                    x = np.stack(chans).astype(np.float32) / 255.0
                    res = np.zeros(chans[0].shape, np.uint8)
                    with torch.no_grad():
                        for r0 in range(0, x.shape[1], 1024):
                            lo, hi = max(r0 - 8, 0), min(r0 + 1024 + 8, x.shape[1])
                            y = layer(torch.from_numpy(x[:, lo:hi])[None].to(device))[0, 0].cpu().numpy()
                            nrow = min(1024, x.shape[1] - r0)
                            res[r0:r0 + nrow] = np.round(y[r0 - lo:r0 - lo + nrow] * 255)
                    res[mask >= 3] = 0
                    profile.update(compress="deflate")
                    tmp = out.with_suffix(".tmp.tiff")
                    with rasterio.open(tmp, "w", **profile) as dst:
                        dst.write(res, 1); dst.write(mask, 2)
                    os.replace(tmp, out)
                side = (base / "fixmix_pf" / f"{pid}.json").read_text()   # same footprint/catalogue as fixmix_pf
                (base / a.name / f"{pid}.json").write_text(side.replace("/fixmix_pf/", f"/{a.name}/"))
            print(window, aoi, a.name, len(pids), "passes", flush=True)


def cmd_ckpt(a):
    import torch
    state = torch.load(TR / f"{a.name}.pt", map_location="cpu")
    from types import ModuleType
    _, config = matcher()                                   # also installs limosat's pytorch_lightning stubs
    mc = ModuleType("pytorch_lightning.callbacks.model_checkpoint")

    class ModelCheckpoint:
        pass
    mc.ModelCheckpoint = ModelCheckpoint
    sys.modules.setdefault("pytorch_lightning.callbacks", ModuleType("pytorch_lightning.callbacks"))
    sys.modules.setdefault("pytorch_lightning.callbacks.model_checkpoint", mc)
    with torch.serialization.safe_globals([(ModelCheckpoint, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint")]):
        sd = torch.load(config.matcher.checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    ck = {"state_dict": sd}                                  # tensors only; limosat reads ["state_dict"]
    n = 0
    for key, (A, B) in state["lora"].items():
        i, name = key.split(".")
        suffix = f"loftr_coarse.layers.{i}.{name}.weight"
        hits = [k for k in sd if k.endswith(suffix)]
        if len(hits) != 1:
            raise SystemExit(f"checkpoint key for {suffix}: {hits}")
        sd[hits[0]] = sd[hits[0]] + (B @ A).to(sd[hits[0]].dtype)
        n += 1
    out = TR / f"{a.name}_eloftr.ckpt"
    torch.save(ck, out)
    print(f"merged {n} LoRA updates -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index")
    t = sub.add_parser("train"); t.add_argument("--mode", choices=("frozen", "joint"), required=True)
    t.add_argument("--out", required=True); t.add_argument("--steps", type=int, default=6000)
    t.add_argument("--patience", type=int, default=8); t.add_argument("--lora-lr", type=float, default=3e-4)
    r = sub.add_parser("render"); r.add_argument("--name", required=True); r.add_argument("--windows", default="jul,oct")
    r.add_argument("--aois", default=""); r.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("ckpt"); c.add_argument("--name", required=True)
    a = p.parse_args()
    {"index": cmd_index, "train": cmd_train, "render": cmd_render, "ckpt": cmd_ckpt}[a.cmd](a)


if __name__ == "__main__":
    main()
