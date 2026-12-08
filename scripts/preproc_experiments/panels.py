"""Side-by-side band-1 images of every arm for one frame: whole frame (decimated) and a full-resolution crop.
Usage: python panels.py ARM_ROOT SCENE OUT_PNG [ROW0 COL0 SIZE]"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio

ARMS = ("vae", "vae_hvtex", "hh", "hh_ia", "hh_ia_noclahe", "hh_ia_lee", "hvtex_ia", "hh_grad", "hhhv_snr", "hh_ia_ml")
LABEL = {"vae": "VAE (production)", "vae_hvtex": "VAE, HV texture-denoised", "hh_ia_noclahe": "HH IA-corr., no CLAHE", "hh": "HH dB", "hh_ia": "HH dB, IA-corrected", "hh_ia_lee": "HH dB, IA-corr., Lee 5x5",
         "hvden_ia": "HV ESA-denoised, IA-corr.", "hvtex_ia": "HV texture-denoised, IA-corr.", "hv": "HV raw",
         "hh_grad": "HH-IA gradient magnitude", "hhhv_snr": "HH-IA + HV-tex, SNR-weighted", "hh_ia_ml": "HH-IA, 3x3 multilook"}


def main(root, scene, out, row0=None, col0=None, size=600):
    images = {}
    for arm in ARMS:
        path = Path(root) / arm / f"{scene}.tiff"
        if path.exists():
            with rasterio.open(path) as d:
                images[arm] = d.read(1)
    h, w = next(iter(images.values())).shape
    size = int(size)
    row0 = int(row0) if row0 is not None else h // 2 - size // 2
    col0 = int(col0) if col0 is not None else w // 2 - size // 2
    fig, axs = plt.subplots(2, len(images), figsize=(4.2 * len(images), 8.6))
    for k, (arm, image) in enumerate(images.items()):
        axs[0, k].imshow(image[::8, ::8], cmap="gray", vmin=0, vmax=255)
        axs[0, k].add_patch(plt.Rectangle((col0 / 8, row0 / 8), size / 8, size / 8, fill=False, ec="red"))
        axs[0, k].set_title(LABEL[arm], fontsize=10)
        axs[1, k].imshow(image[row0:row0 + size, col0:col0 + size], cmap="gray", vmin=0, vmax=255)
        axs[1, k].set_title(f"crop {size * 80 / 1000:.0f} km at 80 m", fontsize=9)
        for a in axs[:, k]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle(scene, fontsize=10)
    plt.tight_layout()
    plt.savefig(out, dpi=75)


if __name__ == "__main__":
    main(*sys.argv[1:])
