import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vad.data.common import segments_from_labels


def plot_score_curves(videos, thr: float, path, max_videos: int = 12) -> None:
    """videos need: id, score, labels, alarm. Grey = annotated anomaly, red line = first alarm per segment."""
    vs = videos[:max_videos]
    cols = 2 if len(vs) > 1 else 1
    rows = int(np.ceil(len(vs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 2.2 * rows), squeeze=False)
    for ax, v in zip(axes.ravel(), vs):
        ax.plot(v["score"], lw=1)
        ax.axhline(thr, color="orange", ls="--", lw=0.8)
        for s, e in segments_from_labels(v["labels"]):
            ax.axvspan(s, e, color="grey", alpha=0.25)
            hits = np.flatnonzero(np.asarray(v["alarm"])[s:e + 1])
            if len(hits):
                ax.axvline(s + hits[0], color="red", lw=1)
        ax.set_title(str(v["id"]), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(vs):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_tradeoff(rows, path) -> None:
    """Delay and detection rate versus number of false alarms, one line per (smoothing, persistence)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    groups = {}
    for r in rows:
        groups.setdefault((r["smooth"], r["min_consecutive"]), []).append(r)
    for (s, m), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: (r["n_false_alarms"], r["threshold"]))
        x = [r["n_false_alarms"] for r in rs]
        ax[0].plot(x, [r["delay_frames_mean"] for r in rs], marker="o", ms=3, lw=0.8, label=f"smooth {s}, persist {m}")
        ax[1].plot(x, [r["detection_rate"] for r in rs], marker="o", ms=3, lw=0.8)
    ax[0].set_xlabel("false alarms on normal footage (count)"); ax[0].set_ylabel("mean delay (frames)")
    ax[1].set_xlabel("false alarms on normal footage (count)"); ax[1].set_ylabel("detection rate")
    ax[0].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def select_localization_frames(scores, warmup: int = 0, count: int = 6, min_gap: int = 8):
    """Return high-score frame indices, spread over time rather than six adjacent copies.

    Selection deliberately uses only the model score.  Labels and masks are drawn as annotations later,
    never used to decide which frames look most suspicious.
    """
    scores = np.asarray(scores)
    candidates = np.argsort(scores[warmup:])[::-1] + warmup
    picked = []
    for t in candidates:
        if all(abs(int(t) - p) >= min_gap for p in picked):
            picked.append(int(t))
            if len(picked) == count:
                break
    return sorted(picked)


def plot_localization_panels(store, error_maps, scores, labels, alarms, path, *, masks=None,
                             warmup: int = 0, count: int = 6, min_gap: int = 8,
                             sigma: float = 0.0) -> list[int]:
    """Save target-frame/error-map panels for the most suspicious, causally scored frames.

    ``error_maps`` is the per-pixel next-frame prediction error.  It is therefore available for every
    predictor (including U-Net), unlike attention maps, and is a faithful explanation of the score.
    When masks are available their contours are shown only as ground-truth context.
    """
    from vad.eval.metrics import blur_maps

    chosen = select_localization_frames(scores, warmup, count, min_gap)
    if not chosen:
        return []
    maps = np.asarray(error_maps, dtype=np.float32)
    if sigma > 0:
        maps = blur_maps(maps, sigma)
    # One scale per video makes heat intensity comparable within the saved panel.  Do not use masks/labels.
    vmax = float(np.percentile(maps[warmup:] if len(maps) > warmup else maps, 99.0))
    vmax = max(vmax, 1e-8)
    fig, axes = plt.subplots(len(chosen), 2, figsize=(8, 3.4 * len(chosen)), squeeze=False)
    for row, t in enumerate(chosen):
        frame = store.read_frame(t).transpose(1, 2, 0)
        title = f"frame {t}  score={float(scores[t]):.2f}"
        if alarms is not None and alarms[t]:
            title += "  ALARM"
        if labels is not None:
            title += f"  label={int(labels[t])}"
        axes[row, 0].imshow(frame)
        axes[row, 0].set_title(title, fontsize=9)
        axes[row, 0].axis("off")
        axes[row, 1].imshow(frame)
        heat = axes[row, 1].imshow(maps[t], cmap="inferno", vmin=0, vmax=vmax, alpha=0.62)
        if masks is not None and np.any(masks[t]):
            axes[row, 1].contour(masks[t], levels=[0.5], colors="cyan", linewidths=0.7)
        axes[row, 1].set_title("prediction-error heatmap" + (" (cyan: annotation)" if masks is not None else ""), fontsize=9)
        axes[row, 1].axis("off")
    fig.colorbar(heat, ax=axes[:, 1].tolist(), shrink=0.8, label="squared RGB error")
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return chosen
