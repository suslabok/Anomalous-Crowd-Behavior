"""Post-hoc diagnostics for a fixed evaluation run.

This module only explains saved scores.  It never changes a normalizer, threshold, or alarm rule, so it is safe
to use for Protocol B failure analysis after the operating point has been fixed on source-normal validation data.
"""
from __future__ import annotations

import numpy as np

from vad.eval.metrics import _auc, false_alarms, time_to_detection
from vad.eval.scoring import causal_smooth


def diagnose_videos(videos, norm, threshold: float, smooth: int, min_consecutive: int, warmup: int = 0):
    """Return one diagnostic row per video and one per annotated anomaly segment.

    ``videos`` has the same raw-score contract as ``vad.eval.sweep.load_scores``.  Scores are normalised and
    smoothed exactly as in evaluation; labels are used only to describe errors, never to select the rule.
    """
    video_rows, segment_rows = [], []
    for v in videos:
        score = causal_smooth(norm(v["raw"]), smooth)
        alarm = score > threshold
        if min_consecutive > 1:
            run = 0
            for i, above in enumerate(alarm):
                run = run + 1 if above else 0
                alarm[i] = run >= min_consecutive
        alarm[:warmup] = False
        labels = np.asarray(v["labels"]) > 0
        active = slice(warmup, None)
        normal_scores, anomaly_scores = score[active][~labels[active]], score[active][labels[active]]
        false_count, normal_hours = false_alarms(alarm, labels, v["fps"], warmup=warmup)
        recs = time_to_detection(alarm, labels, v["fps"], warmup=warmup)
        video_rows.append(dict(
            video=v["id"], frames=len(labels), frame_auc=_auc(labels[active], score[active]),
            normal_score_mean=float(normal_scores.mean()) if len(normal_scores) else float("nan"),
            anomaly_score_mean=float(anomaly_scores.mean()) if len(anomaly_scores) else float("nan"),
            score_peak=float(score[active].max()) if len(score[active]) else float("nan"),
            score_peak_frame=int(warmup + score[active].argmax()) if len(score[active]) else None,
            false_alarms=false_count, normal_seconds=normal_hours * 3600,
            segments=len(recs), detected=sum(r["detected"] for r in recs),
        ))
        for n, r in enumerate(recs, start=1):
            s, e = r["start"], r["end"]
            seg_scores = score[s:e + 1]
            hit = np.flatnonzero(alarm[s:e + 1])
            segment_rows.append(dict(
                video=v["id"], segment=n, start=s, end=e, duration_frames=e - s + 1,
                detected=r["detected"], first_alarm_frame=(s + int(hit[0])) if len(hit) else None,
                delay_frames=r["delay_frames"], delay_seconds=r["delay_s"],
                censored=r["censored"], carryover=r["carryover"],
                peak_score=float(seg_scores.max()), peak_frame=int(s + seg_scores.argmax()),
                onset_score=float(score[s]), threshold=float(threshold),
            ))
    return video_rows, segment_rows
