"""M1 encoding check: compressed size of each band of a physical product under candidate encodings.
Usage: python encoding_sizes.py FLOAT32_PRODUCT.tif   (float32 dB from make_physical.py --float32-dir)"""
import os, sys, tempfile
import numpy as np
import rasterio

CREATION = dict(driver="GTiff", tiled=True, blockxsize=512, blockysize=512, compress="zstd", zstd_level=9)


def size(array, predictor):
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        path = os.path.join(tmp, "x.tif")
        with rasterio.open(path, "w", width=array.shape[1], height=array.shape[0], count=1, dtype=array.dtype,
                           predictor=predictor, **CREATION) as dst:
            dst.write(array, 1)
        return os.path.getsize(path) / 1e6


def code(db, lo, step, dtype, top):
    c = np.clip(np.rint((db - lo) / step), 0, top - 1) + 1
    return np.where(np.isfinite(db), c, 0).astype(dtype)


with rasterio.open(sys.argv[1]) as src:
    hh, hv, ia, mask = src.read()
print(f"frame {hh.shape}, {hh.size / 1e6:.1f} Mpx")
for name, db in (("hh", hh), ("hv", hv)):
    for label, lo, step, dtype, top in (("u16 0.01 dB", -80, 0.01, np.uint16, 65535), ("u16 0.05 dB", -80, 0.05, np.uint16, 65535),
                                        ("u16 0.1 dB", -80, 0.1, np.uint16, 65535),
                                        ("u8 0.157 dB", -40 if name == "hh" else -50, 40 / 254, np.uint8, 255)):
        c = code(db, lo, step, dtype, top)
        q = np.where(c > 0, lo + (c.astype(np.float64) - 1) * step, np.nan)
        err = (q - db)[np.isfinite(db) & np.isfinite(q)]
        print(f"{name} {label:12s} {size(c, 2):6.1f} MB  rms err {np.sqrt(np.mean(err ** 2)):.4f} dB "
              f"max {np.abs(err).max():.3f}  clipped {np.mean((c == 1) | (c == top)) * 100:.3f} %")
print(f"ia  u16 0.01 deg   {size(np.rint(ia / 0.01).astype(np.uint16), 2):6.1f} MB")
print(f"ia  u16 0.01 deg every 16th px {size(np.rint(ia[::16, ::16] / 0.01).astype(np.uint16), 2):6.3f} MB")
print(f"mask u8           {size(mask.astype(np.uint8), 1):6.2f} MB")
