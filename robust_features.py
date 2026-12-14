"""Robustness study R1/R2, step 1: non-behavioural inputs computed from the face crops.

    python robust_features.py        -> work/robust/features_robust.csv

Per participant, from 64 evenly spaced crops:
  I_*  image statistics (colour, brightness, contrast, saturation, sharpness)
  L_*  the mean 8 x 8 thumbnail (192 values): coarse colour layout, no expression
  F_*  the mean frozen ConvNeXt-Tiny embedding (768 values): pretrained weights, no training
"""
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as Fn
from PIL import Image

import config as C

N_FRAMES = 64
OUT = C.DATA_ROOT / "work" / "robust"


def load(files):
    return torch.from_numpy(np.stack([np.asarray(Image.open(f).convert("RGB").resize((C.IMG_SIZE, C.IMG_SIZE)), dtype=np.float32) / 255
                                      for f in files])).permute(0, 3, 1, 2)          # N,3,H,W in [0,1]


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = timm.create_model(C.EXPERIMENTS["convnext_spatial"][0], pretrained=True, num_classes=0).to(dev).eval()
    cfg = net.pretrained_cfg
    mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(dev); std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(dev)
    lap = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3).to(dev)
    man = pd.read_csv(C.MANIFEST)
    rows = []
    for k, sid in enumerate(man["subject_id"]):
        files = sorted((C.FACES_DIR / sid).glob("*.jpg"))
        files = [files[j] for j in np.linspace(0, len(files) - 1, min(N_FRAMES, len(files))).round().astype(int)]
        x = load(files).to(dev)
        g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
        mx, mn = x.max(1).values, x.min(1).values
        sat = ((mx - mn) / (mx + 1e-6)).mean()
        blur = Fn.avg_pool2d(g, 5, 1, 2)
        r = {"subject_id": sid,
             **{f"I_mean_{c}": x[:, i].mean().item() for i, c in enumerate("rgb")},
             **{f"I_sd_{c}": x[:, i].std(dim=(1, 2)).mean().item() for i, c in enumerate("rgb")},
             "I_lum_mean": g.mean().item(), "I_lum_sd": g.std(dim=(2, 3)).mean().item(),
             "I_lum_sd_over_time": g.mean(dim=(1, 2, 3)).std().item(),
             "I_saturation": sat.item(),
             "I_sharpness": Fn.conv2d(g, lap).var(dim=(2, 3)).mean().log().item(),
             "I_highfreq": (g - blur).abs().mean().item()}
        thumb = Fn.adaptive_avg_pool2d(x, 8).mean(0).flatten().cpu().numpy()
        r.update({f"L_{i:03d}": v for i, v in enumerate(thumb)})
        emb = torch.cat([net((x[i:i + 32] - mean) / std) for i in range(0, len(x), 32)]).mean(0).cpu().numpy()
        r.update({f"F_{i:03d}": v for i, v in enumerate(emb)})
        rows.append(r)
        if k % 20 == 0:
            print(k, sid, len(files), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "features_robust.csv", index=False)
    print("wrote", OUT / "features_robust.csv", len(rows))


if __name__ == "__main__":
    main()
