"""Collect every metrics.json written by evaluate.py and summarise repeated runs as mean +- std over seeds.

    python scripts/aggregate_seeds.py --eval-dir <drive>/results/eval --out <drive>/results/seed_summary

A run name ending in ``_s<seed>`` belongs to the group without that suffix. The earlier single-seed runs (seed 42) are mapped to
their group through LEGACY so they count as one of the seeds. With 2 or 3 seeds the std is only a rough guide: call a difference real only
when the seed ranges do not overlap.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LEGACY = {  # earlier runs, seed 42, identical recipe
    "ped2_unet_lr1e3_sa": ("ped2_unet", 42), "ped2_vit_skip_sa": ("ped2_vit_skip", 42), "ped2_dual_skip_sa": ("ped2_dual_skip", 42),
    "ped2_dual_skip_e15_sa": ("ped2_abl_flow_control", 42), "ped2_dual_skip_mem_e15_sa": ("ped2_abl_mem_control", 42),
    "ped2_vit_skip_e15_sa": ("ped2_abl_vit_skip_e15", 42), "avenue_unet_e6_sa": ("avenue_unet_e6", 42),
}


def run_name(m: dict) -> str:
    ck = m.get("ckpt", "copy_last")
    return Path(ck).parent.name if "/" in ck else ck


def load_runs(eval_dir) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(eval_dir).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        run = run_name(m)
        if run in LEGACY:
            group, seed = LEGACY[run]
        elif re.search(r"_s\d+$", run):
            group, seed = re.sub(r"_s\d+$", "", run), int(run.rsplit("_s", 1)[1])
        else:
            group, seed = run, 0
        d = m["detection"]["tol_0"]
        eff = m.get("efficiency") or {}
        rows.append(dict(group=group, seed=seed, run=run, source=m["source"], target=m["target"],
                         auc_micro=m["frame_auc_micro_causal"], auc_macro=m["frame_auc_macro_causal"],
                         auc_published_style=m["frame_auc_micro_pervideo_norm"], detected_pct=100 * d["n_detected"] / max(d["n_segments"], 1),
                         delay_mean=d["delay_frames_mean"], false_alarms_per_hour=d["false_alarms_per_hour"],
                         params_m=(eff.get("params") or 0) / 1e6, fps=eff.get("fps")))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    g = df.groupby(["group", "source", "target"])
    out = g.agg(n_seeds=("seed", "nunique"), auc_mean=("auc_micro", "mean"), auc_std=("auc_micro", lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
                auc_min=("auc_micro", "min"), auc_max=("auc_micro", "max"), macro=("auc_macro", "mean"), published_style=("auc_published_style", "mean"),
                detected_pct=("detected_pct", "mean"), delay=("delay_mean", "mean"), fa_per_hour=("false_alarms_per_hour", "mean"),
                params_m=("params_m", "first"), fps=("fps", "mean")).reset_index()
    # copy-last-frame needs no model: beating it is the minimum bar (Ped2 only has a copy row)
    copy = out[out.group.str.startswith("copy_last")].set_index("target")["auc_mean"].to_dict()
    def verdict(r, margin=0.005):          # within +-0.005 AUC of the copy baseline counts as a tie (no-skip models are identical to it)
        if r.group.startswith("copy_last") or r.target not in copy:
            return "n/a"
        return "yes" if r.auc_min > copy[r.target] + margin else ("no" if r.auc_max < copy[r.target] - margin else "tie")
    out["beats_copy_last"] = [verdict(r) for r in out.itertuples()]
    return out.sort_values(["target", "auc_mean"], ascending=[True, False]).reset_index(drop=True)


def plot(df: pd.DataFrame, summary: pd.DataFrame, path, target="ped2", prefix="ped2_"):
    s = summary[(summary.target == target) & (summary.source == target)].sort_values("auc_mean")
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.2), dpi=140)
    ax.barh(s.group, s.auc_mean, xerr=s.auc_std.fillna(0), color="#2f5d8a", height=0.6, capsize=3)
    for i, grp in enumerate(s.group):
        pts = df[(df.group == grp) & (df.target == target) & (df.source == target)].auc_micro
        ax.scatter(pts, [i] * len(pts), color="#c8553d", s=14, zorder=3)
    copy = summary[summary.group.str.startswith("copy_last") & (summary.target == target)]
    if len(copy):
        ax.axvline(float(copy.auc_mean.iloc[0]), color="#9aa3ad", ls="--", lw=1)
    ax.set_xlim(max(0.5, s.auc_min.min() - 0.03), min(1.0, s.auc_max.max() + 0.02))
    ax.set_xlabel("causal frame AUC  (bar = mean, whisker = std, dots = seeds, dashed = copy-last-frame)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load_runs(a.eval_dir)
    s = summarize(df)
    df.to_csv(out / "all_runs.csv", index=False); s.to_csv(out / "seed_summary.csv", index=False)
    plot(df, s, out / "ped2_seed_summary.png")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(s)


if __name__ == "__main__":
    main()
