"""T7: untrained score-level HH+HV fusion inside EfficientLoFTR, for the T3 harness.

Each channel goes through the pretrained backbone and coarse attention on its own (HH with HH, HV with HV), so every
comparison is like with like. The coarse similarity is then the weighted sum of the two channels' similarities:
    sim = w * <hh0, hh1> / C + (1 - w) * <hv0, hv1> / C
done exactly by concatenating sqrt(2w)*hh and sqrt(2(1-w))*hv features (CoarseMatching divides by sqrt of the channel
count), followed by the model's own dual-softmax and mutual-nearest selection. Fine refinement uses the HH channel
(its backbone fine features and coarse features), so only the coarse choice of matches is fused.

How the two channels reach the matcher without changing limosat: PairProcessor._patch is patched (in the T7 worker
process only) so that for a pass rendered under .../<setting>/hh/<pass>.tiff it also samples .../<setting>/hv/<pass>.tiff
and packs the two uint8 patches into one uint16 tile (hh | hv << 8). FusedLoFTR.match_batch unpacks them. Phase
correlation and every gate read the HH file as usual.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def install_patch():
    from limosat import pairs
    if getattr(pairs.PairProcessor, "_t7_patched", False):
        return
    original = pairs.PairProcessor._patch

    def _patch(self, path, center):
        image, valid = original(self, path, center)
        p = Path(path)
        if p.parent.name != "hh":
            return image, valid
        hv, hv_valid = original(self, p.parent.parent / "hv" / p.name, center)
        packed = image.astype(np.uint16) | (hv.astype(np.uint16) << 8)
        return packed, valid

    pairs.PairProcessor._patch = _patch
    pairs.PairProcessor._t7_patched = True


class FusedLoFTR:
    """Wraps a loaded limosat EfficientLoFTR (shares its model); eager execution."""

    def __init__(self, base, weight_hh: float, mode: str = "sum"):
        self.mode = mode   # sum: weighted similarity sum (AND-like); max: elementwise max of the two confidence matrices (OR-like).
        # The production model skips the dual softmax, so the confidences are the scaled similarities themselves.
        self.base = base
        self.config = base.config
        self.device = base.device
        self.model = base.model
        self.w = float(weight_hh)

    def match(self, source, target):
        return self.match_batch((source,), (target,))[0]

    def match_batch(self, sources, targets):
        import torch
        from limosat.efficientloftr import _split_matches, _synchronize
        n = len(sources)
        if not 1 <= n <= self.config.tile_batch_size:
            raise ValueError("tile batch is empty or exceeds tile_batch_size")

        def tensors(images, shift):
            v = np.stack([((np.asarray(im, np.uint16) >> shift) & 255).astype(np.uint8) for im in images])
            return torch.from_numpy(v).to(device=self.device, dtype=torch.float32)[:, None] / 255.0

        with torch.inference_mode():
            hh = self._encode(tensors(sources, 0), tensors(targets, 0))
            hv = self._encode(tensors(sources, 8), tensors(targets, 8))
            data = self._suffix(hh, hv, tuple(np.asarray(sources[0]).shape))
        _synchronize(self.device)
        return _split_matches(data, n)

    def _encode(self, image0, image1):
        import torch
        batch = image0.shape[0]
        features = self.model.backbone(torch.cat((image0, image1), dim=0))
        c0, c1 = features["feats_c"].split(batch)
        c0, c1 = self.model.loftr_coarse(c0, c1)
        return c0, c1, features["feats_x2"], features["feats_x1"]

    def _suffix(self, hh, hv, image_shape):
        import torch
        model = self.model
        c0, c1, x2, x1 = hh
        v0, v1 = hv[0], hv[1]
        data = {"bs": c0.shape[0], "hw0_i": image_shape, "hw1_i": image_shape, "hw0_c": c0.shape[2:],
                "hw1_c": c1.shape[2:], "feats_x2": x2, "feats_x1": x1}
        m = model.config["resolution"][0] // model.config["resolution"][1]
        data["hw0_f"] = [c0.shape[2] * m, c0.shape[3] * m]
        data["hw1_f"] = [c1.shape[2] * m, c1.shape[3] * m]
        flat = lambda t: t.flatten(2).transpose(1, 2)
        c0, c1, v0, v1 = map(flat, (c0, c1, v0, v1))
        if self.mode == "sum":
            a, b = (2 * self.w) ** 0.5, (2 * (1 - self.w)) ** 0.5
            model.coarse_matching(torch.cat((a * c0, b * v0), -1), torch.cat((a * c1, b * v1), -1), data)
        else:
            dh, dv = dict(data), dict(data)
            model.coarse_matching(c0, c1, dh)
            model.coarse_matching(v0, v1, dv)
            conf = torch.maximum(dh["conf_matrix"], dv["conf_matrix"]) if self.mode == "max" else \
                self.w * dh["conf_matrix"] + (1 - self.w) * dv["conf_matrix"]
            data["conf_matrix"] = conf
            data.update(**model.coarse_matching.get_coarse_match(conf, data))
        c0 = c0 / c0.shape[-1] ** 0.5
        c1 = c1 / c1.shape[-1] ** 0.5
        f0, f1 = model.fine_preprocess(c0, c1, data)
        model.fine_matching(f0, f1, data)
        return data
