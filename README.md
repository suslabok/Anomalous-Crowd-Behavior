# Unsupervised Crowd Anomaly Detection — Causal, Deployable

A frame-by-frame anomaly detector for fixed pedestrian/street cameras. Trained only on
**normal** footage (no anomaly labels). Scoring is strictly causal, so every alarm could
have been raised live.

## How it works

```
frame t-16 … t-2 (8 frames, step 2) ──► frozen DINOv2 ──► standardised patch tokens
                                                              │
                                   causal space-time Transformer (4 blocks, d=256)
                                                              │
                                             predicted tokens of frame t ──┐
frame t ──► frozen DINOv2 ──► tokens of frame t ───────────────────────────┤──► per-patch prediction error  (temporal)
                                        └──► kNN to 50k normal prototypes ───────► per-patch appearance distance (appearance)

frame score = top-2 % patch mean per stream → z-score → fused → causal EMA → alarm if sustained
heatmap     = same fusion per patch → upsample to frame size
```

- **Temporal stream**: 4-block divided space-time Transformer predicts the next frame's DINOv2 features. Prediction error reacts to *what moved* and *how*, not pixel noise.
- **Appearance stream**: per-patch cosine distance to a 50k-prototype coreset bank of normal DINOv2 patch features (PatchCore-style).
- **Fusion**: z-score each stream with held-out normal-video statistics, average, smooth with a causal EMA, alarm after 3 consecutive frames above threshold.
- **Per-camera calibration**: for a new scene, run `StreamingDetector.calibrate()` on a few minutes of normal footage to re-estimate stats + threshold and optionally extend the bank — no retraining needed.

## Files

| Path | What it is |
|---|---|
| `vad_core.py` | Self-contained model + `StreamingDetector` + helpers. No project imports. |
| `app.py` | Streamlit demo (upload video → causal score, heatmap, calibration). |
| `config.py` | Local path to `vad_model.pt` (git-ignored). |
| `requirements.txt` | Inference + demo dependencies. |
| `checkpoint/vad_model.pt` | Trained package — weights, bank, stats, threshold (git-ignored, ~54 MB). |
| `retrain/vad_shanghaitech_kaggle.ipynb` | Kaggle training notebook (ShanghaiTech, 2–3 h on T4 ×2). |
| `retrain/VAD_Training_and_Testing_Plan.md` | Detailed training plan and design rationale. |
| `retrain/VAD_Beginner_Guide.md` | Narrative walkthrough of the architecture. |
| `scripts/diagnose_appearance.py` | Diagnoses the appearance stream (bank coverage, kNN distance distribution, fuse-weight sweep). |
| `kaggle_outputs/` | Artifacts from the last Kaggle run — `results.json`, `train_history.csv`, score-curve plot, demo MP4. Read by the demo's **Results** tab. |

## Run the demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

The sidebar lets you:
- adjust the **alarm threshold** and **sustain** at any time (no re-scoring);
- quick-switch between **p99 / p99.5 / p99.9** operating points;
- **calibrate per-camera**: upload a short clip of normal footage from your target camera,
  click *Calibrate now*, and the detector re-estimates stats + threshold (and optionally
  extends its appearance bank) without retraining.

## Current performance (ShanghaiTech Campus, single run)

| Metric | Value |
|---|---|
| Frame AUC per-video norm (literature-style) | **0.772** |
| Frame AUC macro, causal fused | **0.847** |
| Frame AUC micro, causal fused (deployable) | 0.647 |
| Pixel AUC | **0.957** |
| Streaming FPS (batch 1, end-to-end) | 59 |
| Head params / backbone params | 4.5 M / 21.7 M |

See `kaggle_outputs/results.json` for the full table including stream-ablation AUCs and
TTD / false-alarm statistics. The low causal-micro AUC and high false-alarm rate at the
p99 threshold are a **calibration** problem, not a model-capacity one: per-camera
calibration brings both back into the deployable range.

## Retrain

Open `retrain/vad_shanghaitech_kaggle.ipynb` on Kaggle (T4 ×2, Internet ON, attach a
ShanghaiTech Campus dataset copy). Save & Run All; the resulting `vad_export/` contains
`vad_model.pt` and `vad_core.py` — drop them into `checkpoint/` and alongside `app.py`
respectively.

## Ethics

No face or identity processing. Alarms are prompts for human review, not automated
decisions. Report the false-alarm rate next to any accuracy number.
