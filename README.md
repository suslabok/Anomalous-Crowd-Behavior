# Unsupervised Spatial-Temporal Transformer for Early Detection and Localization of Anomalous Crowd Behavior

COMP 493 final-year project, Department of Computer Science and Engineering, Kathmandu University.
Authors: Sushma Acharya, Aayusha Jaspau. Supervisor: Dr. Pankaj Raj Dawadi.

A video model is trained **only on normal crowd footage** to predict the next frame. Where the prediction is badly wrong,
something unusual is happening: that gives a per-frame anomaly score and a per-pixel error map (localization).

Two things set this project apart from most published video-anomaly-detection work:

1. **Early detection is a primary metric.** Besides AUC we report *time-to-detection*: how many frames after an anomaly
   starts the alarm fires. Scoring is strictly causal, so the score of frame *t* never uses a later frame.
2. **Zero-shot cross-dataset transfer** (Protocol B): train on ShanghaiTech, test on Ped2 / Avenue / UCF-Crime with no
   fine-tuning and a fixed alarm threshold, next to the usual within-dataset test (Protocol A).

## Where the project stands (29 Nov 2026)

| Done | Not done yet |
|---|---|
| Data pipeline for Ped2, Avenue and ShanghaiTech, converted and verified on the real files | Training and evaluation on Avenue and ShanghaiTech |
| Causal evaluation harness (frame/pixel AUC, time-to-detection, false alarms, FPS), heatmap panels (`--localize`) and a Protocol B error-analysis tool | Protocol B (zero-shot) runs |
| Four models: copy-last-frame, U-Net, spatial ViT, dual-branch (spatial + temporal + cross-attention) | Heatmap figures from real runs, backbone and efficiency studies |
| Memory bank and auxiliary losses (code, trained once on Ped2) | Remaining ablations, several seeds, literature comparison table |
| Full Ped2 comparison of all models | Demo application and the final report |

**Ped2 results so far** (lr 1e-3, cosine schedule; single seed, 12 test videos, 5 genuine onsets):

| Model | Frame AUC (causal micro) | Mean delay (frames) | False alarms | Params | FPS |
|---|---|---|---|---|---|
| U-Net | **0.906** | **33.6** | 1 | 1.9 M | 204 |
| Spatial ViT + skip | 0.884 | 39.6 | 1 | 7.2 M | 140 |
| Dual branch + skip | 0.886 | 38.8 | 1 | 11.7 M | 53 |
| Dual + skip, 15 epochs, no memory | 0.867 | 37.8 | 1 | 11.7 M | about 70 |
| Dual + skip + memory, 15 epochs | 0.867 | 37.8 | 1 | 12.1 M | about 70 |

What we learned: the plain U-Net is still the best model; the Transformer models beat the copy-last-frame baseline only after a
full-resolution convolutional skip path was added to their decoder (a deviation from the proposal that must be disclosed); the memory
bank made no measurable difference; differences below about 0.02 AUC or 10 frames of delay are within noise at this sample size.
Findings, caveats, the experiment log and the deviations list are in `docs/PROJECT_GUIDE.md` (Part B).

**Next steps:** (1) train and evaluate on ShanghaiTech (U-Net and spatial ViT first, `data.target_stride=16 train.max_epochs=10`);
(2) Avenue; (3) Protocol B zero-shot (ShanghaiTech -> Ped2, Avenue, UCF-Crime) with error analysis; (4) decide what to do about the
memory bank; (5) ablations, several seeds, localization figures, literature comparison table; (6) demo and report. Full list: B2.

**Google Drive** (`MyDrive/vad_project/`): `archives/` processed dataset tars (Ped2, Avenue, ShanghaiTech), `raw/` original downloads
(deletable), `checkpoints/<run_name>/`, `logs/`, `results/eval/...` and dataset preview images. Details: C9.

## Documentation

| File | Read it for |
|---|---|
| [docs/PROJECT_GUIDE.md](docs/PROJECT_GUIDE.md) | **Start here.** Part A: setup, commands, working together, gotchas. Part B: definitions, status, remaining work, results, experiment log. Part C: what every file contains, data, models, evaluation, scripts, tests, config keys, Drive layout |
| `configs/default.yaml` | Every setting, commented |
| `notebooks/colab_setup.ipynb` | The original Colab setup notebook (current cells are in guide section A2) |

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
(`!python -m vad.data.flow ped2`, then `data.flow_mode=precomputed`). Full command list: `docs/PROJECT_GUIDE.md`, section A3.

## Repository layout

```
train.py                 training entry point (auto-resumes from Drive)
configs/default.yaml     all settings (OmegaConf, overridable on the command line)
vad/data/                dataset converters, causal clip sampling, optical flow, torch datasets
vad/models/              copy-last, U-Net, spatial ViT, temporal branch, dual-branch, memory bank, decoder, losses
vad/eval/                causal scoring, metrics, report, operating-point sweep, plots, model runner
vad/utils/               Colab-aware paths, seeding, LR schedule
vad/lit_module.py        PyTorch Lightning wrapper (loss, optimiser, validation skill)
scripts/                 evaluate, verify_dataset, sweep_operating_points, error_analysis, sanity_overfit, diagnose_floor
tests/                   unit tests on synthetic data (run before every push)
docs/                    reference documentation
```

Never commit datasets or tokens (`*.ckpt` data inside `checkpoint/` and eval results inside `evals/` are git-ignored —
add your own files there).

## Lightweight Streamlit demo

The demo presents causal score traces, alarm state, predicted frames and prediction-error heatmaps for a short uploaded
video. It is deliberately not enabled until a final checkpoint has been chosen and evaluated.

Folder layout for the demo (the `checkpoint/` and `evals/` directories are tracked but their contents are not — add
your own files there):

```
checkpoint/
  <your-checkpoint>.ckpt        # place your final .ckpt here
evals/
  <your-eval-run>/              # place your results/eval/<run> folder here
    normalizer.json
    metrics.json
```

```bash
pip install -r requirements.txt
cp config.example.py config.py
# Fill FINAL_CHECKPOINT_PATH and FINAL_EVAL_DIR in config.py.
streamlit run app.py
```

`FINAL_CHECKPOINT_PATH` should point to a `.ckpt` inside `checkpoint/` and `FINAL_EVAL_DIR` to a results folder inside
`evals/`. The eval folder must come from `scripts/evaluate.py` for the exact same checkpoint; it supplies the frozen
normalizer and alarm threshold. `config.py` is ignored by Git, so local model paths and deployment choices are not
committed. The interface itself also describes these requirements and keeps the detector in a visible warm-up state for
its first `clip_len` frames.
