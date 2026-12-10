"""Threshold curves on the joint-model validation tiles (10 Dec): for each model, recall of labelled ice matches
(mutual nearest + raw coarse similarity > t) against the share of open-water cells with any target above t, over t.
Tells whether training improved the matcher (curve moves up-left) or only shifted its operating point along the same
curve (which a threshold change would also do). Usage: JOINT_INDEX=joint_index_v2.json python curve.py fixmix jnt_v1 ..."""
import json, sys
import numpy as np
import torch
import torch.nn.functional as F
import train_joint as tj

T = np.arange(10.0, 45.1, 2.5)


def model_for(name):
    m, _ = tj.matcher(); device = m.device
    if name == "fixmix":
        return m, tj.make_input_layer(fixed=True).to(device)
    layer, state = tj._load_layer(name, device)
    if state["lora"]:
        tj.add_lora(m.model)
        for i, l in enumerate(m.model.loftr_coarse.layers):
            for n in tj.LORA_TARGETS:
                A, B = state["lora"][f"{i}.{n}"]
                getattr(l, n).A.data.copy_(A); getattr(l, n).B.data.copy_(B)
    return m, layer


def main():
    saved = json.loads((tj.TR / tj.INDEX).read_text())
    tiles = [tuple(t[:5]) + (tuple(t[5]), tuple(t[6])) + tuple(t[7:]) for t in saved["tiles"]]
    labels = [tuple(np.array(v) for v in lab) for lab in saved["labels"]]
    val = [t for t in tiles if t[0] == "val"]
    batch = [r for r in (tj.load_tile(t, labels) for t in val) if r is not None]
    print(f"{len(batch)} val tiles, {sum(len(b['i']) for b in batch)} labelled cells, "
          f"{sum(len(b['neg']) for b in batch)} water cells")
    print("model      " + " ".join(f"t={t:4.1f}      " for t in T))
    for name in sys.argv[1:]:
        m, layer = model_for(name); device = m.device; model = m.model
        pos, neg = [], []
        with torch.no_grad():
            for b in batch:
                img = torch.from_numpy(b["img"][None]).to(device, torch.float32) / 255.0
                x = torch.cat((img[:, 0:3], img[:, 3:6]), 0)
                feats = model.backbone(layer(x))
                c0, c1 = feats["feats_c"].split(1)
                c0, c1 = model.loftr_coarse(c0, c1)
                c0 = c0.flatten(2).transpose(1, 2); c1 = c1.flatten(2).transpose(1, 2)
                C = c0.shape[-1]
                s = torch.einsum("nlc,nsc->nls", c0 / C ** 0.5, c1 / C ** 0.5)[0] / model.coarse_matching.temperature
                if len(b["i"]):
                    i = torch.as_tensor(b["i"], device=device); j = torch.as_tensor(b["j"], device=device)
                    mutual = (s[i].argmax(1) == j) & (s[:, j].argmax(0) == i)
                    v = torch.where(mutual, s[i, j], torch.full_like(s[i, j], -1e9))
                    pos.append(v.cpu().numpy())
                if len(b["neg"]):
                    neg.append(s[torch.as_tensor(b["neg"], device=device)].max(1).values.cpu().numpy())
        pos, neg = np.concatenate(pos), np.concatenate(neg)
        print(f"{name:10s} " + " ".join(f"{(pos > t).mean():.2f}/{(neg > t).mean():.2f}  " for t in T), flush=True)
        del m, model, layer; torch.cuda.empty_cache()
    print("cells: recall of labelled ice matches / share of water cells with a match above t (production t = 25)")


if __name__ == "__main__":
    main()
