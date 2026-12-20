"""Patch vad_model.pt in place to set a new fuse_w (and nothing else).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "checkpoint" / "vad_model.pt"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="path to vad_model.pt")
    ap.add_argument("--w", type=float, default=0.0,
                    help="new fuse_w (0.0 = appearance only, 1.0 = temporal only)")
    args = ap.parse_args()

    if not 0.0 <= args.w <= 1.0:
        raise SystemExit(f"--w must be in [0.0, 1.0], got {args.w}")

    path = Path(args.model)
    if not path.is_file():
        raise SystemExit(f"model not found: {path}")

    print(f"[load] {path}")
    pkg = torch.load(path, map_location="cpu", weights_only=False)
    old = float(pkg["cfg"]["fuse_w"])
    pkg["cfg"]["fuse_w"] = float(args.w)
    torch.save(pkg, path)
    print(f"[bake] fuse_w: {old:.2f} -> {args.w:.2f}")
    print(f"       0.0 = appearance only · 1.0 = temporal only")
    print(f"[done] saved to {path}")


if __name__ == "__main__":
    main()
