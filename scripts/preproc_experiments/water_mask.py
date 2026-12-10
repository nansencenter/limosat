"""Option 1 (10 Dec): post-match open-water filter that does not remove melt-ponded ice.
An estimate is flagged as water only if BOTH (a) AMSR2 ASI <= 15 % at its source node on the source day and (b) a SAR
test on the source pass says water. ASI alone reads ponded pack ice as water in summer; SAR alone confuses wind-roughened
water with ice; requiring both keeps ponded ice (low ASI but ice-like in SAR) and drops clear open water.

SAR features at each node (source pass, 11 x 11 px = 880 m box): mean and std of IA-corrected HV (hvtex_ia_noclahe) and
HH (hh_ia_noclahe), from the uint8 dB codes. The SAR rule is a logistic regression fitted on October nodes where ASI is
trustworthy (ice: ASI >= 90 %, water: ASI <= 2 %), checked on held-out pairs and on R2 July (ponded pack).

Report per arm (fixmix_pf, jnt_v2t*), window and AOI: estimates flagged, coverage on ASI classes after the filter, and
whether flagged estimates are the inconsistent ones (|d - median of fixmix estimates within 15 km|, km).
Usage (rank5 env): python water_mask.py [--arms fixmix_pf,jnt_v2t20,jnt_v2t21,jnt_v2t22]"""
import argparse, glob, hashlib, json, os
from pathlib import Path

import numpy as np

import step1_score as s

EXP = Path(os.environ.get("EXP", "/Home/seachu/eloftr-preproc-exp"))
AOIS = ("R2-north-greenland-pack", "P1-fram", "P4-nansen-barents")
BOX, ASI_MAX, LOCAL_M = 11, 15.0, 15000.0
_IMG = {}


def _feat_img(window, aoi, pid):
    """(transform, 4 x H x W float32 features: hv mean, hv std, hh mean, hh std; NaN where invalid)."""
    key = (window, aoi, pid)
    if key not in _IMG:
        import rasterio
        from scipy.ndimage import uniform_filter
        out = []
        for ch in ("hvtex_ia_noclahe", "hh_ia_noclahe"):
            with rasterio.open(EXP / "passes" / window / aoi / ch / f"{pid}.tiff") as ds:
                v = ds.read(1).astype(np.float32); ok = ds.read(2) < 3; tr = ds.transform
            ok &= v > 0
            w = uniform_filter(ok.astype(np.float32), BOX)
            m = uniform_filter(np.where(ok, v, 0), BOX) / np.maximum(w, 1e-6)
            m2 = uniform_filter(np.where(ok, v * v, 0), BOX) / np.maximum(w, 1e-6)
            sd = np.sqrt(np.maximum(m2 - m * m, 0))
            bad = w < 0.5
            m[bad] = np.nan; sd[bad] = np.nan
            out.append((tr, m, sd))
        if len(_IMG) > 6:
            _IMG.pop(next(iter(_IMG)))
        _IMG[key] = out
    return _IMG[key]


def features(window, aoi, pid, xy):
    f = np.full((len(xy), 4), np.nan, np.float32)
    for k, (tr, m, sd) in enumerate(_feat_img(window, aoi, pid)):
        col = ((xy[:, 0] - tr.c) / tr.a).astype(int); row = ((xy[:, 1] - tr.f) / tr.e).astype(int)
        ins = (row >= 0) & (row < m.shape[0]) & (col >= 0) & (col < m.shape[1])
        f[ins, 2 * k] = m[row[ins], col[ins]]; f[ins, 2 * k + 1] = sd[row[ins], col[ins]]
    return f


def products(run):
    out = {}
    for m in glob.glob(str(EXP / "runs" / run / "work/pair-products/primary/*.json")):
        meta = json.load(open(m)); out[meta["pair_id"]] = (meta, m[:-5] + ".npz")
    return out


def held_out(pid):
    return int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 4 == 0


class LogisticRegression:
    """Class-balanced logistic regression on standardised features (Newton steps; no sklearn in the rank5 env)."""

    def __init__(self, **_):
        pass

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = np.c_[(X - self.mu) / self.sd, np.ones(len(X))]
        wt = np.where(y, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        b = np.zeros(Z.shape[1])
        for _ in range(30):
            p = 1 / (1 + np.exp(-Z @ b))
            g = Z.T @ (wt * (p - y)); H = (Z * (wt * p * (1 - p))[:, None]).T @ Z + 1e-6 * np.eye(len(b))
            b -= np.linalg.solve(H, g)
        self.b = b
        self.coef_ = np.array([b[:-1] / self.sd]); self.intercept_ = np.array([b[-1] - (b[:-1] * self.mu / self.sd).sum()])
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-(np.c_[(X - self.mu) / self.sd, np.ones(len(X))] @ self.b)))
        return np.c_[1 - p, p]


def roc_auc_score(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def calibrate():
    """Logistic regression water-vs-ice on October nodes with trustworthy ASI (fixmix_pf runs: all field nodes)."""
    rng = np.random.default_rng(0)
    X, y, test = [], [], []
    for aoi in AOIS:
        for pid, (meta, npz) in products(f"oct-{aoi}-fixmix_pf").items():
            d = np.load(npz); xy = d["source_xy_m"]
            sic = s._sic_nodes(npz, meta)
            land = s._land(xy)
            sel = ~land & ((sic >= 90) | (sic <= 2))
            idx = np.flatnonzero(sel)
            if idx.size > 300:
                idx = rng.choice(idx, 300, replace=False)
            f = features("oct", aoi, meta["source_image_id"], xy[idx])
            ok = np.isfinite(f).all(1)
            X.append(f[ok]); y.append((sic[idx] <= 2)[ok]); test.append(np.full(ok.sum(), held_out(pid)))
    X, y, test = np.concatenate(X), np.concatenate(y), np.concatenate(test)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[~test], y[~test])
    p = clf.predict_proba(X[test])[:, 1]
    print(f"calibration: {(~test).sum()} train / {test.sum()} held-out nodes (October, ASI ice >= 90 %, water <= 2 %); "
          f"water share {y.mean():.2f}")
    print(f"  held-out AUC {roc_auc_score(y[test], p):.3f}; at p > 0.5: water recall {(p[y[test]] > 0.5).mean():.3f}, "
          f"ice called water {(p[~y[test]] > 0.5).mean():.4f}")
    names = ("hv mean", "hv std", "hh mean", "hh std")
    print("  coefficients:", ", ".join(f"{n} {c:+.3f}" for n, c in zip(names, clf.coef_[0])), f"intercept {clf.intercept_[0]:+.2f}")
    # dB reading of the HV mean class centres (code 1..255 over -40..-16 dB)
    for lab, name in ((True, "water"), (False, "ice")):
        print(f"  {name}: HV mean code median {np.median(X[y == lab, 0]):.0f} "
              f"(~{-40 + np.median(X[y == lab, 0]) * 24 / 255:.1f} dB), HV std {np.median(X[y == lab, 1]):.1f}")
    return clf


def report(clf, arms):
    from scipy.spatial import cKDTree
    print("\nper arm: estimates flagged as water (ASI <= 15 % AND SAR water); local consistency of kept vs flagged "
          "estimates (|d - median fixmix within 15 km| p50/p90 km); coverage by ASI class before -> after the filter")
    print(f"{'w':3s} {'aoi':3s} {'arm':10s} {'estimates':>9s} {'flagged':>8s} {'ASI<=15 kept as ice':>19s}  "
          f"{'kept p50/p90':>12s} {'flagged p50/p90':>15s}  ice cov  water cov before->after")
    for w in ("jul", "oct"):
        for aoi in AOIS:
            ref = products(f"{w}-{aoi}-fixmix_pf")
            for arm in arms:
                A = products(f"{w}-{aoi}-{arm}")
                if not A:
                    continue
                n_est = n_flag = n_low = 0; kept, flagged = [], []
                ice_cov, wat_b, wat_a = [], [], []
                for pid in sorted(set(A) & set(ref)):
                    meta, fa = A[pid]; da = np.load(fa); db = np.load(ref[pid][1])
                    ok = da["available"]; xy = da["source_xy_m"]
                    sic = s._sic_nodes(fa, meta); sea = ~s._land(xy)
                    low = ok & sea & (sic <= ASI_MAX)
                    flag = np.zeros(len(ok), bool)
                    if low.any():
                        f = features(w, aoi, meta["source_image_id"], xy[low])
                        good = np.isfinite(f).all(1)
                        pw = np.zeros(len(f)); pw[good] = clf.predict_proba(f[good])[:, 1]
                        flag[np.flatnonzero(low)[pw > 0.5]] = True
                    n_est += (ok & sea).sum(); n_flag += flag.sum(); n_low += low.sum()
                    okb = db["available"]
                    if okb.sum() >= 10:
                        fx = db["source_xy_m"][okb]; fd = db["displacement_m"][okb]; tree = cKDTree(fx)
                        rng = np.random.default_rng(1)
                        for sel, acc in ((ok & sea & ~flag, kept), (flag, flagged)):
                            idx = np.flatnonzero(sel)
                            if idx.size > 150:
                                idx = rng.choice(idx, 150, replace=False)
                            for k in idx:
                                nb = [n for n in tree.query_ball_point(xy[k], LOCAL_M) if np.hypot(*(fx[n] - xy[k])) > 1]
                                if len(nb) >= 3:
                                    acc.append(np.hypot(*(da["displacement_m"][k] - np.median(fd[nb], 0))) / 1e3)
                    ice = sea & (sic >= 50); wat = sea & (sic <= 5)
                    if ice.sum() >= 20:
                        ice_cov.append(((ok & ~flag)[ice]).mean())
                    if wat.sum() >= 20:
                        wat_b.append(ok[wat].mean()); wat_a.append((ok & ~flag)[wat].mean())
                q = lambda v: f"{np.percentile(v, 50):5.2f}/{np.percentile(v, 90):5.2f}" if len(v) > 20 else "    -/-    "
                print(f"{w:3s} {aoi[:2]:3s} {arm:10s} {n_est:9d} {n_flag:8d} {n_low - n_flag:10d} of {n_low:6d}  "
                      f"{q(kept):>12s} {q(flagged):>15s}  {100 * np.mean(ice_cov):5.1f}%  "
                      f"{100 * np.mean(wat_b) if wat_b else np.nan:4.1f}% -> {100 * np.mean(wat_a) if wat_a else np.nan:4.1f}%",
                      flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", default="fixmix_pf,jnt_v2t20,jnt_v2t21,jnt_v2t22")
    a = p.parse_args()
    clf = calibrate()
    import pickle
    (EXP / "train").mkdir(exist_ok=True)
    pickle.dump(clf, open(EXP / "train/water_sar_logreg.pkl", "wb"))
    report(clf, a.arms.split(","))


if __name__ == "__main__":
    main()
