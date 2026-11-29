"""Why do the Transformers sit at the copy-last-frame baseline? A decoder that only sees one 256-dim token per
16x16 patch can only produce the COARSE part of the frame change. This script measures how much of the real
frame-to-frame change (target - last frame) survives if it is low-pass filtered to patch resolution.

    python scripts/diagnose_floor.py data.dataset=ped2 --n 256

It prints the training loss (MSE + gradient loss, as in train.py) of: copying the last frame, and of a PERFECT
predictor of the change at resolution 16x16 / 8x8 / 4x4 / full. If the 16x16 row is barely below the copy row,
no patch-token decoder can beat the baseline however well it trains: it needs a full-resolution path (model.skip=true).
No training, runs in seconds.
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vad.data.datasets import build_train_val
from vad.models.losses import gradient_loss
from vad.utils.paths import get_paths
from vad.utils.seed import set_seed


def lowpass(x, cell):
    return x if cell == 1 else F.interpolate(F.avg_pool2d(x, cell), scale_factor=cell, mode="nearest")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=256)
    args, overrides = ap.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config), OmegaConf.from_dotlist(overrides))
    set_seed(cfg.seed)
    train, _, _ = build_train_val(cfg, get_paths(cfg))
    idx = torch.linspace(0, len(train) - 1, args.n).long().tolist()
    items = [train[i] for i in idx]
    clip, target = torch.stack([it["clip"] for it in items]), torch.stack([it["target"] for it in items])
    last = clip[:, -1]
    delta = target - last

    def loss(pred):
        return (F.mse_loss(pred, target) + cfg.train.gdl_weight * gradient_loss(pred, target)).item()

    copy = loss(last)
    print(f"clips={args.n}  size={tuple(target.shape[-2:])}   copy-last-frame loss {copy:.5f}")
    print(f"  MSE part {F.mse_loss(last, target).item():.6f}   gradient part {gradient_loss(last, target).item():.6f}")
    print("\nbest possible loss if the change is predicted perfectly only down to a given resolution:")
    print(f"{'resolution':>14} {'loss':>9} {'skill':>7}")
    for cell, name in ((16, "16x16 (tokens)"), (8, "8x8"), (4, "4x4"), (2, "2x2"), (1, "full (pixels)")):
        l = loss(last + lowpass(delta, cell))
        print(f"{name:>14} {l:>9.5f} {1 - l / copy:>+7.3f}")


if __name__ == "__main__":
    main()
