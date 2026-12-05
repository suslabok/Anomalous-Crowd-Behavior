# Unsupervised Spatial-Temporal Transformer for Early Detection and Localization of Anomalous Crowd Behavior

A video model is trained **only on normal crowd footage** to predict the next frame. Where the prediction is badly wrong,
something unusual is happening: that gives a per-frame anomaly score and a per-pixel error map (localization).

Two things set this project apart from most published video-anomaly-detection work:

1. **Early detection is a primary metric.** Besides AUC we report _time-to-detection_: how many frames after an anomaly
   starts the alarm fires. Scoring is strictly causal, so the score of frame _t_ never uses a later frame.
2. **Zero-shot cross-dataset transfer** (Protocol B): train on ShanghaiTech, test on Ped2 / Avenue / UCF-Crime with no
   fine-tuning and a fixed alarm threshold, next to the usual within-dataset test (Protocol A).

## Where the project stands (2 Dec 2026)

| Done                                                                                                                                             | Not done yet                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ |
| Data pipeline for Ped2, Avenue and ShanghaiTech, converted and verified on the real files                                                        | Better ShanghaiTech source model (longer training did not help, see below)                 |
| Causal evaluation harness (frame/pixel AUC, time-to-detection, false alarms, FPS), heatmap panels (`--localize`), Protocol B error-analysis tool | Protocol B for UCF-Crime (converter not yet run on real data)                              |
| Four models: copy-last-frame, U-Net, spatial ViT, dual-branch (spatial + temporal + cross-attention)                                             | Heatmap figures from real runs, backbone and efficiency studies                            |
| Memory bank and auxiliary losses (code, trained once on Ped2, no effect)                                                                         | Remaining ablations (flow, fusion, loss terms), several seeds, literature comparison table |
| Protocol A: all Ped2 models, Avenue U-Net and dual, ShanghaiTech U-Net, ViT and dual                                                             | Final report                                                                               |
| Protocol B: ShanghaiTech U-Net, ViT and dual zero-shot to Ped2 and Avenue                                                                        |                                                                                            |

**Results so far** (lr 1e-3, cosine schedule; single seed everywhere; frame AUC is the causal micro AUC; delay is over detected segments with genuine onsets only, so read it together with the detection count):

| Setting                            | Model                                     | Frame AUC             | Detected  | Mean delay (frames) | False alarms       |
| ---------------------------------- | ----------------------------------------- | --------------------- | --------- | ------------------- | ------------------ |
| Ped2, Protocol A                   | U-Net                                     | **0.906**             | 11/12     | 33.6                | 1 / 32 s           |
| Ped2, Protocol A                   | Spatial ViT + skip                        | 0.884                 | 11/12     | 39.6                | 1 / 32 s           |
| Ped2, Protocol A                   | Dual + skip                               | 0.886                 | 11/12     | 38.8                | 1 / 32 s           |
| Ped2, Protocol A                   | Dual + skip, 15 ep, with / without memory | 0.867 / 0.867         | 11/12     | 37.8                | 1 / 32 s           |
| Avenue, Protocol A                 | U-Net, 6 ep                               | 0.861                 | 43/74     | 11.8                | 31 / 459 s (243/h) |
| Avenue, Protocol A                 | Dual + skip, 6 ep                         | 0.867                 | 49/74     | 12.5                | 33 / 459 s (259/h) |
| ShanghaiTech, Protocol A           | U-Net, 10 ep, stride 16                   | 0.662                 | 34/194    | 42.3                | 5 / 945 s (19/h)   |
| ShanghaiTech, Protocol A           | Spatial ViT + skip, same recipe           | 0.678                 | 38/194    | 46.3                | 8 / 945 s (30.5/h) |
| ShanghaiTech, Protocol A           | Dual + skip, same recipe                  | 0.679                 | 40/194    | 45.4                | 9 / 945 s (34.3/h) |
| ShanghaiTech to Avenue, Protocol B | U-Net                                     | 0.882                 | 26/74     | 29.6                | 2 / 459 s (15.7/h) |
| ShanghaiTech to Avenue, Protocol B | Spatial ViT + skip                        | 0.872                 | 27/74     | 29.1                | 5 / 459 s (39.2/h) |
| ShanghaiTech to Avenue, Protocol B | Dual + skip                               | 0.869                 | 25/74     | 29.9                | 6 / 459 s (47.1/h) |
| ShanghaiTech to Ped2, Protocol B   | U-Net / ViT / dual                        | 0.803 / 0.763 / 0.773 | 0/12 each | n/a                 | 0 / 32 s           |

What we learned so far:

- No architecture clearly wins. The plain U-Net (1.9 M parameters) matches or beats the ViT (7.2 M) and the dual-branch model (11.7 M) on Ped2 and on Avenue, and on ShanghaiTech all three are within 0.017 causal AUC; the dual model equals the ViT to three decimals, so the temporal branch and flow add nothing measurable at this budget. Differences below about 0.02 AUC are noise at one seed. The Transformers beat the copy-last-frame baseline only after a full-resolution convolutional skip path was added to their decoder, a deviation from the proposal that must be disclosed. A 15-epoch Ped2 ablation confirms the skip path is what makes them learn: without it ViT and dual have validation skill 0.000 and give identical metrics to four decimals (they output the last frame, causal AUC 0.867); with it skill is +0.27. Also note that on Ped2 causal micro AUC alone does not separate the 15-epoch skip models (0.859 to 0.867) from that copy baseline, so report the copy row beside every table. Flow, fusion and loss-term ablations and seeds are still to do.
- The memory bank made no measurable difference on Ped2 (one dataset, one seed, untuned loss weights: a null result for this design, not proof memory cannot help).
- Zero-shot ShanghaiTech to Avenue loses no AUC compared with training on Avenue and has far fewer false alarms, but detects fewer segments (not a clean comparison: different epochs, one seed).
- Zero-shot ShanghaiTech to Ped2 fails at the fixed threshold (0/12 detected). Even with an oracle threshold only 5/12 are found, so the scores themselves limit transfer; Ped2 and ShanghaiTech also define "anomalous" differently (cycling is anomalous in Ped2).
- Protocol B does not favour the proposed architecture: to Avenue the U-Net (0.882) edges the ViT (0.872) and the dual model (0.869), to Ped2 all three detect nothing at the fixed ShanghaiTech threshold. This is a negative result for the proposal's transfer hypothesis (single seed).
- The ShanghaiTech source model is weak (causal AUC 0.66 to 0.68 for all models). Training the U-Net twice as long (20 epochs) raised validation skill from +0.069 to +0.108 but left AUC (0.658) and detections (34/194) unchanged, so training length is not the limit; validation skill on normal video does not predict anomaly detection. Causal micro AUC (0.66) is well below macro AUC (0.79), which suggests a scene-dependent score scale (untested).
- Pixel AUC (0.93 to 0.98 everywhere) is dominated by background and says nothing about localization quality. Differences below about 0.02 AUC or 10 frames of delay are within noise.

Full tables, findings, assumptions (Ped2 10 fps, ShanghaiTech test 24 fps) and the run log are in **`docs/EXPERIMENT_LOG.md`**. Deviations from the proposal are in `docs/PROJECT_GUIDE.md` (B3).

**Next steps:** (1) test a causal scene-adaptive score normalizer on the saved ShanghaiTech scores (CPU only) and rerun Protocol B if it helps; (2) error analysis on the Avenue Protocol B runs; (3) the remaining Ped2 ablations (flow on/off, fusion, loss terms); (4) UCF-Crime subset; (5) seeds, localization figures, literature table; (6) demo app and report. Full prioritised list (R1 to R15): `docs/EXPERIMENT_LOG.md`, section 2.

**Google Drive** (`MyDrive/vad_project/`): `archives/` processed dataset tars (Ped2, Avenue, ShanghaiTech, about 8 GB for ShanghaiTech), `raw/` original downloads (optional once the archives exist; keep the download links), `checkpoints/<run_name>/` (never commit), `logs/`, `results/eval/<run>_<source>_to_<target>/` (the source of truth for every table) and dataset preview images. Details: guide section C9 and log section 7.

## Demo app

```
pip install -r requirements.txt
streamlit run app.py
```

Uses the checkpoint in `checkpoint/` and the matching `evals/<run>/` folder (or `VAD_DEMO_CHECKPOINT` / `VAD_DEMO_EVAL_DIR`, or a local `config.py`).
The alarm threshold and normaliser are the frozen ones from `evaluate.py`; they are never fitted to an upload. Tabs: Analyse (upload, score timeline with threshold and alarm bands,
frame inspector with heatmap and localisation box, CSV export), Model (operating point and measured metrics), Results (tables and figures).

## Documentation

| File                                                     | Read it for                                                                                                                                                                                                                                                             |
| -------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md)           | **Start here for how to work on the project.** Part A: setup, commands, working together, gotchas. Part B: definitions, status summary, Ped2 results, deviations. Part C: what every file contains, data, models, evaluation, scripts, tests, config keys, Drive layout |
| [docs/IMPROVEMENT_REPORT.md](docs/IMPROVEMENT_REPORT.md) | **Latest audit**: what changed on 3 Dec, the scene-normalisation negative result, literature table, ranked list of missing proposal items with commands                                                                                                                 |
| [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md)         | **Where things stand.** Status by phase, remaining work, every result (Protocol A and B), findings, run log, Drive contents. Update after every run, from VS Code only                                                                                                  |
| `configs/default.yaml`                                   | Every setting, commented                                                                                                                                                                                                                                                |
| `notebooks/colab_setup.ipynb`                            | The original Colab setup notebook (current cells are in guide section A2)                                                                                                                                                                                               |

## Quick start (Colab, T4 GPU)

```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
!git clone https://github.com/suslabok/Anomalous-Crowd-Behavior.git /content/vad-transformer 2>/dev/null || (cd /content/vad-transformer && git pull)
%cd /content/vad-transformer
!pip install -q -r requirements.txt
!python -m vad.data.prepare unpack ped2          # also: avenue, shanghaitech
!python -m pytest -q tests
```

Train and evaluate the current best-practice recipe (learning rate 1e-3, cosine schedule) on Ped2:

```python
!python train.py data.dataset=ped2 model.name=unet train.lr=1e-3 train.scheduler=cosine run_name=ped2_unet_demo
!python scripts/evaluate.py --ckpt /content/drive/MyDrive/vad_project/checkpoints/ped2_unet_demo --dataset ped2 --plots
```

Transformer models need `model.skip=true model.head_init=small`; the dual-branch model also needs the flow cache
(`!python -m vad.data.flow ped2`, then `data.flow_mode=precomputed`). Protocol B (zero-shot) is `evaluate.py --ckpt <run> --dataset <target>` and needs the source dataset unpacked as well as the target. Full command list: `docs/PROJECT_GUIDE.md`, section A3.

## Repository layout

```
train.py                 training entry point (auto-resumes from Drive)
configs/default.yaml     all settings (OmegaConf, overridable on the command line)
vad/data/                dataset converters, causal clip sampling, optical flow, torch datasets
vad/models/              copy-last, U-Net, spatial ViT, temporal branch, dual-branch, memory bank, decoder, losses
vad/eval/                causal scoring, metrics, report, operating-point sweep, plots, model runner
vad/utils/               Colab-aware paths, seeding, LR schedule
vad/lit_module.py        PyTorch Lightning wrapper (loss, optimiser, validation skill)
vad/inference.py         causal inference on any video, shared by the app
results/                 eval_metrics/ (real metrics.json), experiments.json, EXPERIMENTS.md, figures/
scripts/                 collect_results, adaptive_norm_experiment, evaluate, verify_dataset, sweep_operating_points, error_analysis, sanity_overfit, diagnose_floor
tests/                   unit tests on synthetic data (run before every push)
docs/                    PROJECT_GUIDE.md (how-to and reference), EXPERIMENT_LOG.md (status and results)
```

Never commit datasets, checkpoints or tokens (`*.ckpt`, data and `outputs/` are git-ignored).
