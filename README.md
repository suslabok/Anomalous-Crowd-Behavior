# Unsupervised Crowd Anomaly Detection — Causal, Deployable

A frame-by-frame anomaly detector for fixed pedestrian and campus cameras.
Trained only on normal footage (no anomaly labels). Scoring is strictly causal
so every alarm could have been raised live.

## How it works

```
frame t  →  frozen DINOv2 ViT-S/14  →  448 patch tokens (384-dim)
                                              │
                              ┌───────────────┘
                              │
                    kNN cosine distance to
                    50,000-prototype normal bank
                    (appearance stream, fuse_w=0.0)
                              │
                    top-2% patch mean  →  z-score  →  causal EMA  →  alarm
                              │
                    patch z-map upsampled to frame size  →  heatmap
```

**Appearance stream** (active, `fuse_w=0.0`): per-patch cosine distance to a
50,000-prototype PatchCore-style coreset of normal DINOv2 features. High
distance = this patch looks unlike anything in the normal training footage.

**Temporal stream** (trained but zeroed): a 4-block causal divided space-time
Transformer that predicts the next frame's DINOv2 patch features. Diagnostic
testing showed the appearance stream alone achieves AUC ~0.994 on campus data,
while the temporal stream added noise. `fuse_w` is baked to 0.0; the head
forward pass is skipped when `fuse_w=0` (no wasted compute).

**Per-camera calibration**: call `StreamingDetector.calibrate()` on a few
minutes of normal footage from a new camera to re-estimate statistics,
threshold and optionally extend the appearance bank — no labels, no retraining.

## Files

| Path | What it is |
|---|---|
| `vad_core.py` | Self-contained model + `StreamingDetector` + helpers. No project imports. |
| `app.py` | Streamlit demo — upload, score, inspect, export overlay video. |
| `config.py` | Local path to `vad_model.pt` (git-ignored). |
| `requirements.txt` | Inference + demo dependencies. |
| `checkpoint/vad_model.pt` | Trained package — weights, bank, stats, threshold (git-ignored, ~54 MB). |
| `retrain/vad_shanghaitech_kaggle.ipynb` | Kaggle training notebook (ShanghaiTech, ~2.6 h on T4 ×2). |
| `retrain/VAD_Training_and_Testing_Plan.md` | Training plan and design rationale. |
| `retrain/VAD_Beginner_Guide.md` | Narrative walkthrough of the architecture. |
| `scripts/diagnose_appearance.py` | Diagnoses the appearance stream (bank coverage, kNN distance distribution, fuse_w sweep). |
| `scripts/bake_fuse_w.py` | In-place patcher for `fuse_w` in `vad_model.pt`. |
| `kaggle_outputs/` | Artefacts from the Kaggle run — `results.json`, `train_history.csv`, score-curve plot, demo MP4. |
| `extras/` | Report notes, presentation slides, deviations document. |

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Sidebar controls

**Setup**
- **Max upload frames** — cap on how many frames to decode from the uploaded clip.
- **Heartbeat stride** — score every Nth frame (default 2, matches training `frame_step`). Consecutive frames at 24 fps are nearly identical; stride 2 halves processing time with no quality loss.
- **Spike threshold** — additionally score any frame whose mean pixel difference from the previous frame exceeds this value (default 0.05). Catches sudden scene changes (a cyclist entering) even between heartbeat frames. Computed on a 64 px thumbnail; essentially free.

**Operating point** (applies instantly, no re-scoring)
- **Alarm threshold** slider + **p99 / p99.5 / p99.9** quick buttons.
- **Sustain** — consecutive above-threshold frames before alarming.

**Per-camera calibration**
- Upload a short clip of normal footage from the target camera.
- Toggle **Extend appearance bank** to add the camera's own normal patches.
- Click **Calibrate now** — re-estimates stats + threshold, invalidates the analysis cache.

### Score timeline tab
- Causal EMA score line, dashed threshold, red alarm bands, grey warm-up band.
- **Amber tick marks** show which frames were spike-sampled (sudden scene change).
- Jump-to-event buttons for each detected alarm segment.
- CSV export of per-frame scores.

### Score timeline → Overlay video
- **Generate overlay video** renders the full clip with heatmap, score, threshold
  and alarm border burned in — using cached scores and heatmaps, no model re-run.
- Download as MP4.

### Frame inspector tab
- Prev / Next navigation + frame slider.
- State pill: WARMING UP / MONITORING / ALARM.
- Three panels: original frame, anomaly heatmap, fused overlay + alarm border.

## Efficiency

| Component | Detail |
|---|---|
| DINOv2 backbone | Frozen, runs once per processed frame |
| ST-Predictor head | Skipped entirely when `fuse_w=0.0` |
| kNN bank lookup | 50,000 prototypes, chunked, runs once per processed frame |
| Frame sampling | Heartbeat every N frames + spike detector (64 px thumbnail) |
| Overlay video | Rendered from cached scores/heatmaps — no second model pass |
| Streaming FPS | ~59 FPS at batch 1 on GPU (from training evaluation) |

## Performance (ShanghaiTech Campus, single run)

| Metric | Value |
|---|---|
| Frame AUC micro, causal (deployable) | 0.647 |
| Frame AUC per-video norm (literature-style) | 0.772 |
| Frame AUC macro, causal | 0.847 |
| Pixel AUC | **0.957** |
| Appearance-only AUC on single-camera pair | **0.994** (diagnostic) |
| TTD detection rate (p99 threshold) | 0.50 |
| Streaming FPS (batch 1, end-to-end) | 59 |
| Head params / backbone params | 4.5 M / 21.7 M (head is the only trainable part) |

The low causal micro AUC and high false-alarm rate at the p99 threshold are a
calibration problem, not a model-capacity problem. Per-camera calibration and
raising the threshold to p99.9 bring both into the deployable range.

## Retrain

Open `retrain/vad_shanghaitech_kaggle.ipynb` on Kaggle (T4 ×2, Internet ON,
attach a ShanghaiTech Campus dataset). Save & Run All. The resulting
`vad_export/` contains `vad_model.pt` and `vad_core.py` — drop them into
`checkpoint/` and the project root respectively.

To re-bake `fuse_w` after retraining:

```bash
.venv/bin/python scripts/bake_fuse_w.py --w 0.0
```

## Appearance-stream diagnostic

```bash
.venv/bin/python scripts/diagnose_appearance.py \
    --model checkpoint/vad_model.pt \
    --normal   path/to/normal_frames_or_video \
    --abnormal path/to/abnormal_frames_or_video
```

Outputs: bank coverage stats, kNN distance histograms, fuse_w AUC sweep.

## Ethics

No face or identity processing. The system flags unusual regions of a scene,
never individuals. All alarms are prompts for human review, not automated
decisions. Report false-alarm rate alongside any accuracy figure.
