"""Diagnose the appearance stream of a trained vad_model.pt package.

The Kaggle run produced app-only AUC = 0.58 (barely better than chance) vs pred-only 0.68
and fused 0.65. This script isolates whether the weakness is bank coverage, distance
distribution, or the fusion weight — without any retraining.

Usage:
    python scripts/diagnose_appearance.py \\
        --model checkpoint/vad_model.pt \\
        --normal   path/to/normal_video_or_frames \\
        --abnormal path/to/abnormal_video_or_frames   # optional, enables AUC + fuse sweep

Pass either:
- a video file (anything cv2 can read),
- a directory of image frames (.jpg / .png, read in lexical order), or
- a glob pattern (quoted) that expands to frames.

Outputs (printed + saved under results/appearance_diag/):
    distances.png    kNN cosine-distance histogram, normal vs abnormal
    bank_hits.png    how often each of the 50k prototypes is the nearest neighbour
    fuse_sweep.csv   AUC micro vs fuse_w ∈ {0.0, 0.1, ..., 1.0} if --abnormal is given
    summary.json     numeric summary of everything above

Run from the repo root.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vad_core import (  # noqa: E402
    StreamingDetector, causal_ema, compute_stats, fuse_frames,
    knn_dist, patch_err, topk_mean,
)


# ------------------------------------------------------------------ frame loaders
def load_frames(src: str, max_frames: int = 1000) -> list[np.ndarray]:
    """Return up to `max_frames` BGR frames from a video, a directory, or a glob."""
    p = Path(src)
    if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}:
        frames = []
        cap = cv2.VideoCapture(str(p))
        while len(frames) < max_frames:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        cap.release()
        return frames
    if p.is_dir():
        imgs = sorted([q for q in p.iterdir()
                       if q.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])[:max_frames]
    else:
        imgs = sorted(glob.glob(src))[:max_frames]
    out = []
    for q in imgs:
        f = cv2.imread(str(q))
        if f is not None:
            out.append(f)
    return out


# ------------------------------------------------------------------ core scoring
@torch.no_grad()
def score_frames(det: StreamingDetector, frames: list[np.ndarray]) -> dict:
    """Score a sequence of consecutive frames and return raw tensors/arrays for analysis.

    Returns:
        patch_app:    (L, N) per-patch kNN distance (appearance stream)
        patch_pred:   (L, N) per-patch MSE in feature space (temporal stream, NaN for warm-up)
        s_app:        (L,) frame-level appearance score (top-k patch mean)
        s_pred:       (L,) frame-level temporal score
        bank_nn_idx:  (L, N) index of the nearest bank prototype per patch (for coverage analysis)
    """
    det.reset()
    cfg = det.cfg
    frac = cfg["topk_frac"]
    bank = det.bank
    k = cfg["knn_k"]

    pa, pp, sa, sp, nn_idx = [], [], [], [], []
    for frame in frames:
        err, app, f = det.patch_scores(frame)      # app: (N,), err: (N,) or None, f: (N,C) raw
        s_app = float(topk_mean(app, frac))
        s_pred = float(topk_mean(err, frac)) if err is not None else float("nan")
        # Nearest-neighbour index per patch (for bank coverage)
        qn = F.normalize(f.float(), dim=-1).to(bank.dtype)
        sim = qn @ bank.T
        nn = int_argtopk(sim, 1)
        pa.append(app.cpu().numpy())
        pp.append(err.cpu().numpy() if err is not None else np.full(app.shape, np.nan, np.float32))
        sa.append(s_app)
        sp.append(s_pred)
        nn_idx.append(nn.cpu().numpy())
    return dict(
        patch_app=np.stack(pa),
        patch_pred=np.stack(pp),
        s_app=np.array(sa, dtype=np.float32),
        s_pred=np.array(sp, dtype=np.float32),
        bank_nn_idx=np.stack(nn_idx),
    )


def int_argtopk(sim: torch.Tensor, k: int) -> torch.Tensor:
    return sim.topk(k, dim=-1).indices.squeeze(-1) if k == 1 else sim.topk(k, dim=-1).indices


# ------------------------------------------------------------------ analyses
def describe(arr: np.ndarray, name: str) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    return {
        "name": name, "n": int(a.size),
        "mean": float(a.mean()), "std": float(a.std()),
        "p05": float(np.percentile(a, 5)), "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
        "min": float(a.min()), "max": float(a.max()),
    }


def bank_coverage(nn_idx: np.ndarray, bank_size: int) -> dict:
    counts = np.bincount(nn_idx.ravel(), minlength=bank_size)
    nonzero = int((counts > 0).sum())
    total = int(counts.sum())
    # Normalised entropy: 1.0 = uniform, 0.0 = one prototype grabs everything
    p = counts[counts > 0] / total
    ent = float(-(p * np.log(p)).sum() / np.log(bank_size))
    return dict(
        bank_size=int(bank_size),
        prototypes_ever_hit=nonzero,
        coverage_frac=nonzero / bank_size,
        normalised_entropy=ent,
        top1_prototype_share=float(counts.max() / total),
        top10_prototype_share=float(np.sort(counts)[-10:].sum() / total),
    )


def try_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        return None
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    mask = np.isfinite(y_score)
    if mask.sum() < 2 or len(np.unique(y_true[mask])) < 2:
        return None
    return float(roc_auc_score(y_true[mask], y_score[mask]))


def fuse_sweep(s_pred_n, s_app_n, s_pred_a, s_app_a, det: StreamingDetector) -> list[dict]:
    """Sweep fuse_w ∈ {0.0 ... 1.0} and report micro AUC of the fused score on the
    labelled concatenation of (normal, abnormal). Uses the trained normalisation stats."""
    stats = det.stats
    ema_a = det.cfg["ema_alpha"]
    y = np.concatenate([np.zeros(len(s_pred_n)), np.ones(len(s_pred_a))])
    rows = []
    for w in np.linspace(0, 1, 11):
        s_pred = np.concatenate([s_pred_n, s_pred_a])
        s_app = np.concatenate([s_app_n, s_app_a])
        fused, _, _ = fuse_frames(s_pred, s_app, stats, float(w))
        sm = causal_ema(fused, ema_a)
        rows.append({"fuse_w": float(w), "auc_fused": try_auc(y, sm)})
    return rows


# ------------------------------------------------------------------ plotting
def save_distance_histogram(normal: np.ndarray, abnormal: np.ndarray | None, out: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not installed; skipping distance histogram")
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, max(np.nanpercentile(normal, 99.9),
                              np.nanpercentile(abnormal, 99.9) if abnormal is not None else 0),
                       80)
    ax.hist(normal.ravel(), bins=bins, alpha=0.55, label=f"normal (n={normal.size:,})",
            density=True, color="#4b86b8")
    if abnormal is not None:
        ax.hist(abnormal.ravel(), bins=bins, alpha=0.55, label=f"abnormal (n={abnormal.size:,})",
                density=True, color="#c8553d")
    ax.set_xlabel("kNN cosine distance to normal bank")
    ax.set_ylabel("density")
    ax.set_title("Appearance stream: per-patch distance distribution")
    ax.legend(); ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"  wrote {out}")


def save_bank_histogram(nn_idx: np.ndarray, bank_size: int, out: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    counts = np.bincount(nn_idx.ravel(), minlength=bank_size)
    counts_sorted = np.sort(counts)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(counts_sorted, color="#4b86b8")
    ax.set_yscale("log")
    ax.set_xlabel("bank prototype (sorted by hit count)")
    ax.set_ylabel("times selected as nearest neighbour (log)")
    ax.set_title(f"Bank usage · {bank_size:,} prototypes, {int((counts > 0).sum()):,} ever hit")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(out, dpi=120); plt.close(fig)
    print(f"  wrote {out}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="checkpoint/vad_model.pt")
    ap.add_argument("--normal",   required=True, help="video / dir / glob of NORMAL frames")
    ap.add_argument("--abnormal", default=None,  help="video / dir / glob of ABNORMAL frames (optional)")
    ap.add_argument("--max-frames", type=int, default=1000)
    ap.add_argument("--out-dir",   default="results/appearance_diag")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[load] model: {args.model}")
    det = StreamingDetector(args.model)
    print(f"[load] device={det.dev} bank={det.bank.shape[0]:,} baked threshold={det.thr:.3f}")

    print(f"[load] normal frames from: {args.normal}")
    normal_frames = load_frames(args.normal, args.max_frames)
    if not normal_frames:
        raise SystemExit("no normal frames loaded")
    print(f"       loaded {len(normal_frames)} normal frames")

    print("[score] normal …")
    nres = score_frames(det, normal_frames)

    ares = None
    if args.abnormal:
        print(f"[load] abnormal frames from: {args.abnormal}")
        abnormal_frames = load_frames(args.abnormal, args.max_frames)
        if abnormal_frames:
            print(f"       loaded {len(abnormal_frames)} abnormal frames")
            print("[score] abnormal …")
            ares = score_frames(det, abnormal_frames)

    # ------- per-patch distance distribution
    summary = {
        "model_path": str(args.model),
        "bank_size": int(det.bank.shape[0]),
        "fuse_w_trained": float(det.cfg["fuse_w"]),
        "topk_frac": float(det.cfg["topk_frac"]),
        "distances": {
            "normal_patch": describe(nres["patch_app"], "normal patch kNN distance"),
            "normal_frame_appscore": describe(nres["s_app"], "normal frame app score"),
            "normal_frame_predscore": describe(nres["s_pred"], "normal frame pred score"),
        },
        "bank_coverage_normal": bank_coverage(nres["bank_nn_idx"], det.bank.shape[0]),
    }
    if ares is not None:
        summary["distances"].update({
            "abnormal_patch": describe(ares["patch_app"], "abnormal patch kNN distance"),
            "abnormal_frame_appscore": describe(ares["s_app"], "abnormal frame app score"),
            "abnormal_frame_predscore": describe(ares["s_pred"], "abnormal frame pred score"),
        })
        # Discriminative power at each layer
        y = np.concatenate([np.zeros(len(nres["s_app"])), np.ones(len(ares["s_app"]))])
        summary["auc_frame_app_only"]  = try_auc(y, np.concatenate([nres["s_app"],  ares["s_app"]]))
        summary["auc_frame_pred_only"] = try_auc(y, np.concatenate([nres["s_pred"], ares["s_pred"]]))
        summary["fuse_sweep"] = fuse_sweep(nres["s_pred"], nres["s_app"],
                                            ares["s_pred"], ares["s_app"], det)
        # Save CSV for the sweep
        import csv
        with open(out_dir / "fuse_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["fuse_w", "auc_fused"])
            w.writeheader(); w.writerows(summary["fuse_sweep"])
        print(f"  wrote {out_dir / 'fuse_sweep.csv'}")

    # ------- plots
    save_distance_histogram(nres["patch_app"],
                            ares["patch_app"] if ares else None,
                            out_dir / "distances.png")
    save_bank_histogram(nres["bank_nn_idx"], det.bank.shape[0], out_dir / "bank_hits.png")

    # ------- summary
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  wrote {out_dir / 'summary.json'}")

    # ------- console report
    print("\n=== DIAGNOSIS ===")
    cov = summary["bank_coverage_normal"]
    print(f"Bank coverage (normal):  {cov['prototypes_ever_hit']:,}/{cov['bank_size']:,} "
          f"({cov['coverage_frac']:.1%}) ever hit · "
          f"top-1 share {cov['top1_prototype_share']:.1%} · "
          f"entropy {cov['normalised_entropy']:.3f}")
    if cov["coverage_frac"] < 0.3:
        print("  -> LOW coverage: the bank over-represents a few prototypes. Rebuild with "
              "larger `bank_size` or smaller `bank_patches_per_frame`, or use a different projection seed.")
    if cov["top1_prototype_share"] > 0.05:
        print("  -> SKEWED: one prototype absorbs >5% of nearest-neighbour hits. "
              "Coreset selection may have collapsed; try a different random seed.")

    n = summary["distances"]["normal_patch"]
    print(f"\nNormal patch distances:  mean={n['mean']:.4f}  p50={n['p50']:.4f}  p99={n['p99']:.4f}")
    if ares:
        a = summary["distances"]["abnormal_patch"]
        print(f"Abnormal patch distances: mean={a['mean']:.4f}  p50={a['p50']:.4f}  p99={a['p99']:.4f}")
        gap = (a["mean"] - n["mean"]) / (n["std"] + 1e-6)
        print(f"  patch-level mean separation = {gap:+.2f} σ   "
              f"(small gap -> appearance alone cannot discriminate)")
        print(f"\nFrame-level AUC (this clip, raw scores, no smoothing):")
        print(f"  app-only  = {summary['auc_frame_app_only']}")
        print(f"  pred-only = {summary['auc_frame_pred_only']}")
        print("\nFuse-weight sweep (0 = app only, 1 = pred only, after causal EMA):")
        for r in summary["fuse_sweep"]:
            auc = r["auc_fused"]
            bar = "#" * int(((auc or 0) - 0.5) * 40) if auc else ""
            print(f"  w={r['fuse_w']:.1f}  AUC={auc if auc is None else f'{auc:.3f}'}  {bar}")
        best = max((r for r in summary["fuse_sweep"] if r["auc_fused"] is not None),
                   key=lambda r: r["auc_fused"], default=None)
        if best is not None:
            print(f"\n  best fuse_w on this clip = {best['fuse_w']:.1f}  (AUC {best['auc_fused']:.3f})")
            if abs(best["fuse_w"] - det.cfg["fuse_w"]) >= 0.2:
                print(f"  -> trained fuse_w={det.cfg['fuse_w']:.1f} is sub-optimal on this split; "
                      f"retune on a proper val set.")
    else:
        print("\n(no --abnormal provided; skipping AUC + fuse sweep)")


if __name__ == "__main__":
    main()
