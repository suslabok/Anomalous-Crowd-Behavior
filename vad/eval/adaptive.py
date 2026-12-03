"""Score normalizers that go beyond one global z-score (numpy only, all causal).

Why: on ShanghaiTech the causal micro AUC (0.66) is far below the macro AUC (0.79). The 13 scenes have different
normal error scales, so one global normalizer ranks frames of different scenes incorrectly when they are pooled.
Two ways to remove the scene effect are provided. Neither looks at a frame after t or at the test labels:

* ``SceneNormalizer``  - per-scene mean/std fitted on NORMAL held-out source video of that scene (the scene id is
  camera metadata, known in advance). Falls back to the global statistics for an unseen scene.
* ``RunningNormalizer`` - statistics of the same video computed from past frames only (``lag`` frames before t, so
  the anomaly that is just starting does not contaminate its own reference). Needs no scene id, so it also
  works on a new camera.
Both are DEPARTURES from the proposal's single source-dataset normalizer and are reported as such.
"""
from __future__ import annotations

import numpy as np

from vad.eval.scoring import Normalizer, fit_normalizer


def scene_of(video_id: str) -> str:
    """ShanghaiTech ids look like ``01_0014`` (scene_clip). Other datasets have a single scene."""
    return video_id.split("_")[0] if "_" in video_id else "all"


class SceneNormalizer:
    def __init__(self, global_norm: Normalizer, per_scene: dict[str, Normalizer]):
        self.global_norm, self.per_scene = global_norm, per_scene

    @staticmethod
    def fit(val_ids, val_raws, warmup: int, min_frames: int = 200) -> "SceneNormalizer":
        groups: dict[str, list] = {}
        for i, r in zip(val_ids, val_raws):
            groups.setdefault(scene_of(str(i)), []).append(np.asarray(r)[warmup:])
        allraw = [r for g in groups.values() for r in g]
        glob = fit_normalizer(allraw)
        # A scene with very few normal frames keeps the global statistics (its own std would be unreliable).
        per = {s: fit_normalizer(g) for s, g in groups.items() if sum(len(x) for x in g) >= min_frames}
        return SceneNormalizer(glob, per)

    def for_video(self, video_id: str) -> Normalizer:
        return self.per_scene.get(scene_of(str(video_id)), self.global_norm)


class RunningNormalizer:
    """z_t = (raw_t - mean(raw[t-lag-window+1 : t-lag+1])) / std(...), causal. Uses an expanding window until ``window``
    frames exist. The first ``warmup`` frames are skipped (replicate-padded clips)."""

    def __init__(self, window: int = 200, lag: int = 30, warmup: int = 8, floor: float = 1e-8):
        self.window, self.lag, self.warmup, self.floor = window, lag, warmup, floor

    def __call__(self, raw) -> np.ndarray:
        x = np.asarray(raw, dtype=np.float64)
        out = np.zeros_like(x)
        c1 = np.concatenate([[0.0], np.cumsum(x)])
        c2 = np.concatenate([[0.0], np.cumsum(x ** 2)])
        for t in range(len(x)):
            hi = t - self.lag + 1                      # exclusive end: frames up to t-lag only
            lo = max(self.warmup, hi - self.window)
            n = hi - lo
            if n < 20:                                  # not enough history yet: stay silent (z = 0)
                continue
            mu = (c1[hi] - c1[lo]) / n
            var = max((c2[hi] - c2[lo]) / n - mu * mu, 0.0)
            out[t] = (x[t] - mu) / max(np.sqrt(var), self.floor)
        return out
