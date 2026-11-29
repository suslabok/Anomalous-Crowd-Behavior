"""Explain failures in an already evaluated run without retuning it.

    python scripts/error_analysis.py --eval-dir /content/drive/MyDrive/vad_project/results/eval/run_name

Writes error_by_video.csv and error_by_segment.csv.  This is particularly useful for Protocol B: compare
ShanghaiTech -> Ped2/Avenue/UCF-Crime runs to identify whether errors are missed onsets, carry-over alarms,
or false positives on otherwise normal videos.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vad.eval.error_analysis import diagnose_videos
from vad.eval.scoring import Normalizer
from vad.eval.sweep import load_scores


def write_csv(path, rows):
    keys = list(rows[0]) if rows else []
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True, help="directory produced by scripts/evaluate.py")
    args = ap.parse_args()
    out = Path(args.eval_dir)
    metrics = json.loads((out / "metrics.json").read_text())
    normalizer = Normalizer.load(out / "normalizer.json")
    _, warmup, videos = load_scores(out / "scores.npz")
    ec = metrics["eval_cfg"]
    video_rows, segment_rows = diagnose_videos(
        videos, normalizer, metrics["threshold"], int(ec["smooth"]), int(ec["min_consecutive"]), warmup,
    )
    write_csv(out / "error_by_video.csv", video_rows)
    write_csv(out / "error_by_segment.csv", segment_rows)
    missed = sum(not r["detected"] for r in segment_rows)
    print(f"{len(video_rows)} videos, {len(segment_rows)} segments ({missed} missed) -> "
          f"{out / 'error_by_video.csv'}, {out / 'error_by_segment.csv'}")


if __name__ == "__main__":
    main()
