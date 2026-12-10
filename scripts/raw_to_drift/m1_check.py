"""M1 checks on physical products of a few frames (limosat env):
  1. encoding: fixmix rendered on the frame from the float32 dB vs from the uint16 code vs from 8-bit requantised dB
     (uint8 output levels; and dB errors);
  2. reproduction: fixmix from the physical product vs the experiment's per-frame arm (make_arms.py fixmix_pf) of the
     same frame: GCPs, valid area and uint8 levels;
  3. a figure per frame: HH, HV, IA, mask, fixmix, and the difference maps.
Usage: python m1_check.py OUT_DIR --frames SCENE [SCENE ...] --phys DIR --f32 DIR [--arm-dir DIR]"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import rasterio

from limosat import physical
from limosat.mosaic import FIXMIX_DEFAULTS

R = FIXMIX_DEFAULTS


def fixmix_frame(hh_db, hv_db, ia, valid, slopes):
    """make_arms._fixmix on one frame (frame-wide CLAHE grid, as fixmix_pf)."""
    from scipy import ndimage as ndi
    da = ia - R["ia_reference_deg"]
    (lo_h, hi_h), (lo_v, hi_v) = R["hh_range_db"], R["hv_range_db"]
    hh = np.clip(np.nan_to_num(hh_db - slopes[0] * da, nan=lo_h), lo_h, hi_h)
    hv = np.clip(np.nan_to_num(hv_db - slopes[1] * da, nan=lo_v), lo_v, hi_v)
    w = valid.astype(np.float32)
    den = np.maximum(ndi.gaussian_filter(w, R["sigma_px"]), 1e-6)
    sm = lambda x: ndi.gaussian_filter(np.where(valid, x, 0.0).astype(np.float32), R["sigma_px"]) / den
    a = np.clip((sm(hh) - lo_h) / (hi_h - lo_h), 0, 1)
    b = np.clip((sm(hv) - lo_v) / (hi_v - lo_v), 0, 1)
    x = (1 - R["hv_weight"]) * a + R["hv_weight"] * b
    image = np.where(valid, np.clip(x * 255.0, 0, 255), 0).astype(np.uint8)
    rows, cols = image.shape
    grid = (max(1, round(cols / R["clahe_tile_px"])), max(1, round(rows / R["clahe_tile_px"])))
    image = cv2.createCLAHE(clipLimit=R["clahe_clip"], tileGridSize=grid).apply(image)
    return np.where(valid, image, 0).astype(np.uint8)


def level_stats(a, b, valid):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))[valid]
    return {"mean_abs": float(d.mean()), "p99_abs": float(np.percentile(d, 99)), "max_abs": int(d.max()),
            "share_equal": float((d == 0).mean()), "share_le1": float((d <= 1).mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out"); p.add_argument("--frames", nargs="+", required=True)
    p.add_argument("--phys", required=True); p.add_argument("--f32", required=True); p.add_argument("--arm-dir")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    report = {}
    for scene in a.frames:
        prod = physical.read_frame.__wrapped__(str(Path(a.phys) / f"{scene}.tif"))
        meta = prod.metadata
        slopes = tuple(meta["ia_slope_db_per_deg"][k] for k in ("hh", "hv"))
        slopes = (slopes[0] if np.isfinite(slopes[0]) else -0.22, slopes[1] if np.isfinite(slopes[1]) else 0.0)
        with rasterio.open(Path(a.f32) / f"{scene}.tif") as src:
            f_hh, f_hv, f_ia, _ = src.read()
        valid = prod.data
        rec = {"slopes": slopes, "banding_hv_db": meta["banding"]["hv_max_abs_step_db"],
               "algorithm": meta["hv"]["algorithm"], "size_mb": Path(a.phys, f"{scene}.tif").stat().st_size / 1e6}
        ref = fixmix_frame(f_hh, f_hv, f_ia, valid, slopes)
        u16 = fixmix_frame(prod.hh_db, prod.hv_db, prod.ia_deg, valid, slopes)
        u8 = fixmix_frame(physical.requantise_u8(prod.hh_db, "hh"), physical.requantise_u8(prod.hv_db, "hv"),
                          prod.ia_deg, valid, slopes)
        rec["u16_vs_f32"] = level_stats(u16, ref, valid)
        rec["u8_vs_f32"] = level_stats(u8, ref, valid)
        for name, f, q in (("hh", f_hh, prod.hh_db), ("hv", f_hv, prod.hv_db)):
            ok = np.isfinite(f) & np.isfinite(q)
            rec[f"{name}_u16_db_err_max"] = float(np.abs(q - f)[ok].max())
            q8 = physical.requantise_u8(f, name)
            ok8 = ok & (f > physical.U8_RANGES[name][0]) & (f < physical.U8_RANGES[name][1])
            rec[f"{name}_u8_db_err_rms_in_range"] = float(np.sqrt(np.mean((q8 - f)[ok8] ** 2)))
            rec[f"{name}_u8_clipped_share"] = float(1 - ok8.sum() / max(ok.sum(), 1))
        arm = None
        if a.arm_dir and (Path(a.arm_dir) / f"{scene}.tiff").exists():
            with rasterio.open(Path(a.arm_dir) / f"{scene}.tiff") as src:
                arm, arm_mask = src.read(1), src.read(2)
                arm_gcps = src.gcps[0]
            with rasterio.open(Path(a.phys) / f"{scene}.tif") as src:
                gcps = src.gcps[0]
            g1 = np.array([(g.row, g.col, g.x, g.y) for g in gcps]); g2 = np.array([(g.row, g.col, g.x, g.y) for g in arm_gcps])
            rec["gcps_identical"] = bool(g1.shape == g2.shape and np.array_equal(g1, g2))
            rec["gcps_max_diff"] = float(np.abs(g1 - g2).max()) if g1.shape == g2.shape else None
            arm_valid = arm_mask < 3
            r, c = min(arm.shape[0], valid.shape[0]), min(arm.shape[1], valid.shape[1])
            rec["shape"] = [list(valid.shape), list(arm.shape)]
            rec["valid_agree"] = float((arm_valid[:r, :c] == valid[:r, :c]).mean())
            both = arm_valid[:r, :c] & valid[:r, :c]
            rec["phys_vs_arm"] = level_stats(u16[:r, :c], arm[:r, :c], both)
        report[scene] = rec
        print(scene, json.dumps(rec), flush=True)
        figure(out / f"m1_{scene[:3]}_{scene[17:32]}.png", scene, prod, ref, u16, u8, arm, valid)
    (out / "m1_report.json").write_text(json.dumps(report, indent=1))


def figure(path, scene, prod, ref, u16, u8, arm, valid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = (slice(None, None, 4), slice(None, None, 4))
    fig, ax = plt.subplots(2, 4, figsize=(20, 10.5))
    panels = [
        (prod.hh_db, "HH sigma0 (dB)", "gray", (-30, -5)), (prod.hv_db, "HV denoised (dB)", "gray", (-35, -15)),
        (prod.ia_deg, "incidence angle (deg)", "viridis", None),
        (prod.mask.astype(float), "mask: 0 sea, 2 land, 255 no data", "tab10", None),
        (ref, "fixmix from float32 (frame CLAHE)", "gray", (0, 255)),
        (u16.astype(int) - ref, "uint16 product - float32 (levels)", "RdBu_r", (-3, 3)),
        (u8.astype(int) - ref, "8-bit requantised - float32 (levels)", "RdBu_r", (-3, 3)),
    ]
    if arm is not None:
        r, c = min(arm.shape[0], u16.shape[0]), min(arm.shape[1], u16.shape[1])
        d = np.full(u16.shape, np.nan); d[:r, :c] = u16[:r, :c].astype(int) - arm[:r, :c]
        panels.append((d, "physical - make_arms fixmix_pf (levels)", "RdBu_r", (-10, 10)))
    for axis, (img, title, cmap, lim) in zip(ax.ravel(), panels):
        img = np.where(valid, img, np.nan) if title.startswith(("uint16", "8-bit", "physical")) else img
        im = axis.imshow(img[s], cmap=cmap, vmin=lim[0] if lim else None, vmax=lim[1] if lim else None,
                         interpolation="nearest")
        axis.set_title(title, fontsize=11); axis.set_xticks([]); axis.set_yticks([])
        fig.colorbar(im, ax=axis, fraction=0.04)
    for axis in ax.ravel()[len(panels):]:
        axis.axis("off")
    fig.suptitle(f"{scene}  (radar geometry, every 4th pixel)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
