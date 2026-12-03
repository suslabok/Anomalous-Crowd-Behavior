"""CPU-only experiment on SAVED scores (scores.npz from evaluate.py): does scene-aware / running normalisation help?

    python scripts/adaptive_norm_experiment.py --scores <run>/scores.npz [--out results.json]

Every variant is calibrated ONLY on the normal held-out validation videos (threshold = percentile of their scores
after the same causal normalisation) and never sees test labels. All variants that were tried are written out,
not only the best one.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vad.eval.adaptive import RunningNormalizer, SceneNormalizer
from vad.eval.report import clean, summarize
from vad.eval.scoring import causal_smooth, choose_threshold, fit_normalizer
from vad.eval.sweep import load_scores


def _metrics(videos, thr, smooth, minc, warm, tol=0):
    """Metrics for videos that already carry a 'z' (normalised raw score)."""
    ident = type("Id", (), {"__call__": lambda self, x: np.asarray(x, dtype=np.float64)})()
    vv = [dict(id=v["id"], raw=v["z"], labels=v["labels"], fps=v["fps"]) for v in videos]
    m = summarize(vv, ident, thr, smooth, minc, [tol], warm)
    d = m["detection"][f"tol_{tol}"]
    return dict(thr=round(float(thr), 3), auc_micro=m["frame_auc_micro_causal"], auc_macro=m["frame_auc_macro_causal"],
                detected=d["n_detected"], segments=d["n_segments"], delay_mean=d["delay_frames_mean"],
                delay_median=d["delay_frames_median"], false_alarms=d["n_false_alarms"],
                fa_per_hour=d["false_alarms_per_hour"])


def run(scores_path, smooth=5, minc=1, pct=99.0, ids_val=None):
    z = np.load(scores_path)
    val_raws, warm, videos = load_scores(scores_path)
    val_ids = [str(i) for i in z["val_ids"]]
    results = {}

    def calibrate(fn):
        zs = [fn(r, i) for r, i in zip(val_raws, val_ids)]
        return choose_threshold([causal_smooth(a, smooth)[warm:] for a in zs], pct)

    # 1) the proposal's baseline: one global z-score
    g = fit_normalizer([r[warm:] for r in val_raws])
    fn = lambda r, vid: g(r)
    for v in videos: v["z"] = fn(v["raw"], v["id"])
    results["global (proposal baseline)"] = _metrics(videos, calibrate(fn), smooth, minc, warm)

    # 2) per-scene statistics from normal validation video
    sn = SceneNormalizer.fit(val_ids, val_raws, warm)
    fn = lambda r, vid: sn.for_video(vid)(r)
    for v in videos: v["z"] = fn(v["raw"], v["id"])
    results["per-scene (val-fitted)"] = _metrics(videos, calibrate(fn), smooth, minc, warm)

    # 3) running statistics of the same video, causal
    for window, lag in [(100, 30), (300, 30), (300, 60)]:
        rn = RunningNormalizer(window=window, lag=lag, warmup=warm)
        fn = lambda r, vid, rn=rn: rn(r)
        for v in videos: v["z"] = fn(v["raw"], v["id"])
        results[f"running (window {window}, lag {lag})"] = _metrics(videos, calibrate(fn), smooth, minc, warm)
    return results


def matched_false_alarm_analysis(scores_path, smooth=5, budgets=(5, 9, 20, 40)):
    """ANALYSIS ONLY (sweeps the threshold using test labels): segments detected for a fixed false-alarm COUNT, for the
    global and per-scene normalizers. Needed because a lower effective threshold detects more but also alarms more."""
    from vad.eval.sweep import load_scores as _ls
    z = np.load(scores_path)
    val_raws, warm, videos = _ls(scores_path)
    val_ids = [str(i) for i in z["val_ids"]]
    g = fit_normalizer([r[warm:] for r in val_raws])
    sn = SceneNormalizer.fit(val_ids, val_raws, warm)
    out = {}
    for label, fn in [("global", lambda r, i: g(r)), ("per-scene", lambda r, i: sn.for_video(i)(r))]:
        for v in videos: v["z"] = fn(v["raw"], v["id"])
        allz = np.concatenate([causal_smooth(v["z"], smooth)[warm:] for v in videos])
        sweep = []
        for thr in np.percentile(allz, np.linspace(90, 99.99, 400)):
            m = _metrics(videos, thr, smooth, 1, warm)
            sweep.append((m["detected"], m["false_alarms"]))
        out[label] = {f"FA<={b}": max([d for d, fa in sweep if fa <= b], default=0) for b in budgets}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.scores)
    print(f"{'variant':36s} AUCmicro AUCmacro det/seg  delay(mean/med)  FA  FA/h")
    for k, r in res.items():
        print(f"{k:36s} {r['auc_micro']:.3f}    {r['auc_macro']:.3f}    {r['detected']}/{r['segments']}  "
              f"{r['delay_mean']:.1f}/{r['delay_median']:.1f}   {r['false_alarms']}  {r['fa_per_hour']:.1f}")
    mf = matched_false_alarm_analysis(a.scores)
    print("\nMatched false-alarm budget (ANALYSIS ONLY, uses test labels): segments detected")
    for k, r in mf.items():
        print(f"  {k:10s}", "  ".join(f"{b}: {d}" for b, d in r.items()))
    if a.out:
        Path(a.out).write_text(json.dumps(clean({"calibrated_on_normal_val": res, "matched_false_alarms_analysis_only": mf}), indent=1))


if __name__ == "__main__":
    main()
