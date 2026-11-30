# Project guide

Everything about the project in one place: how to work on it, where it stands, and a reference for every file.
Part A: working on the project. Part B: project state (definitions, status, remaining work, results, experiment log).
Part C: reference (every file, data, models, training, evaluation, scripts, tests, config, Drive, glossary).
Last updated 29 November 2026. **Keep Part B current: add a line to the changelog (B5) whenever something important changes.**

---

# Part A. Working on the project

## A1. How the pieces connect

```
 Laptop (VS Code)  --git push-->  GitHub  --git pull-->  Colab (free GPU)
   write code                      code only               train / evaluate
                                                              |  reads/writes
                                                              v
                                              Google Drive: MyDrive/vad_project/   (see C9)
```

- **Colab is wiped when a session ends.** Anything that must survive lives on Drive. Datasets are unpacked from a tar on Drive to
  fast local disk (`/content/data/...`) at the start of each session; the optical-flow cache lives on local disk too and is rebuilt.
- **Code changes only through Git.** Never edit code inside Colab; never commit datasets (`*.ckpt`, data and `outputs/` are git-ignored).
- Trained models are downloaded from Drive to a laptop when we build the demo (last phase).

## A2. Setup for a new teammate

1. **GitHub:** accept the collaborator invite (email), then clone and open in VS Code:
   `git clone https://github.com/suslabok/Anomalous-Crowd-Behavior.git`.
2. **Drive:** open the shared `vad_project` folder (Drive -> "Shared with me") -> right-click -> *Organize* -> *Add shortcut* -> **My Drive**.
   The shortcut must be named `vad_project` and sit directly in My Drive, because the code uses `/content/drive/MyDrive/vad_project`.
   The account needs **Editor** access, otherwise checkpoints cannot be written. Files in the folder count against the owner's storage quota.
3. **Colab:** new notebook, Runtime -> Change runtime type -> **T4 GPU**. Run:

```python
from google.colab import drive
drive.mount('/content/drive')
```
```python
!git clone https://github.com/suslabok/Anomalous-Crowd-Behavior.git /content/vad-transformer 2>/dev/null || (cd /content/vad-transformer && git pull)
%cd /content/vad-transformer
!pip install -q -r requirements.txt
!python -m pytest -q tests          # expect 65 passed (61 confirmed on Colab; the 4 Phase 5 tests were added afterwards)
!python -m vad.data.prepare unpack ped2
```
4. **Sanity check:** `!python scripts/verify_dataset.py ped2` should end with `RESULT: OK`.

Every new Colab session: rerun the two cells above (the clone line does a `git pull`). Data preparation steps (downloading, converting) can be done
on a CPU runtime; only training and evaluation need the GPU.

## A3. Day-to-day commands

**Recommended recipe for every model: `train.lr=1e-3 train.scheduler=cosine`.** The config defaults (lr 1e-4, no scheduler) are NOT this recipe.

| Goal | Command (Colab, from `/content/vad-transformer`) |
|---|---|
| Unpack a dataset (every session) | `!python -m vad.data.prepare unpack ped2` (or `avenue`, `shanghaitech`) |
| Train U-Net | `!python train.py data.dataset=ped2 model.name=unet train.lr=1e-3 train.scheduler=cosine run_name=ped2_unet_sa` |
| Train spatial ViT | `... model.name=spatial_vit model.skip=true model.head_init=small train.lr=1e-3 train.scheduler=cosine run_name=ped2_vit_skip_sa` |
| Build optical flow (every session, needed by dual) | `!python -m vad.data.flow ped2` |
| Train dual branch | `... model.name=dual_branch model.skip=true model.head_init=small data.flow_mode=precomputed train.lr=1e-3 train.scheduler=cosine run_name=ped2_dual_skip_sa` |
| Dual + memory bank (Phase 5) | add `model.memory=true` (weights: `train.lambda_recon=0.1 train.lambda_mem=0.0002 train.lambda_compact=0.1`, untuned) |
| Fewer epochs / subsample a big dataset | `train.max_epochs=10 data.target_stride=16` (uses every 16th target frame) |
| Evaluate (Protocol A) | `!python scripts/evaluate.py --ckpt /content/drive/MyDrive/vad_project/checkpoints/<run_name> --dataset ped2 --plots` |
| Zero-shot test (Protocol B) | `... evaluate.py --ckpt <run> --source shanghaitech --dataset ped2` |
| Copy-last-frame baseline | `... evaluate.py --ckpt copy --dataset ped2` |
| Heatmap panels (localization) | `... evaluate.py --ckpt <run> --dataset ped2 --localize` (adds `localization/<video>.png`; `--localization-count N` frames per panel) |
| Protocol B failure analysis | `!python scripts/error_analysis.py --eval-dir <results>/eval/<run>_<source>_to_<target>` (CPU, seconds; never retunes anything) |
| Threshold/delay trade-off | `!python scripts/sweep_operating_points.py --scores <results>/eval/<n>/scores.npz` (analysis only) |
| Convert a new dataset | `!python -m vad.data.prepare prepare <ds> --raw /content/data/raw`, then `pack <ds>`, then `!python scripts/verify_dataset.py <ds>` |
| Tests | `!python -m pytest -q tests` |

Any config value can be overridden on the command line. **Same `run_name` = same checkpoint folder = training RESUMES.** Use a new `run_name`
for a fresh run and include your initials. Paste only the last line of training (`[train] final val skill ...`) and the `RESULTS` block of an
evaluation into chats, never the progress bars.

## A4. Working together

- **Pull before you start, test before you push:** `git pull` -> work -> `!python -m pytest -q tests` -> `git add .` -> `git commit -m "what and why"` -> `git push`.
- **Split work by files:** agree who owns which phase/folder. Tell each other before changing shared files (`configs/default.yaml`, `vad/eval/*`, `vad/data/common.py`): they define the results for everyone.
- **Log every run** in the table below so nothing is lost on Drive.

A new chat has no memory of earlier ones. When asking for help, give it this file, the exact error text (copy from Colab), and the file
you are changing. Code the assistant produces arrives as a zip: unzip it into the repo, run the tests, and push.

## A5. Known gotchas

- **"DataLoader worker ... killed by signal: Killed" means the machine ran out of RAM** (not a bug in the model). Colab free has about 12.7 GB. If it happens: pull the latest code (the training frame cache was the cause on ShanghaiTech), then lower `data.num_workers=1` or `data.batch_size=8`. A run that crashed before finishing epoch 1 has no checkpoint, so rerunning the same command starts fresh.
- **The dual/ViT models only work with `model.skip=true`.** Always report skip on/off in ablations.
- **Use lr 1e-3 + `train.scheduler=cosine` for every model**, and the same recipe (epochs, schedule) for every row of a comparison table.
- Colab runtime resets lose `/content`. Drive survives. Re-run the setup cells every session; the flow cache must be rebuilt each time.
- Training speed is data-loading bound (about 47 s per epoch on Ped2 with 2 workers). ShanghaiTech needs `data.target_stride` and fewer epochs.
- TensorFlow messages ("Could not find cuda drivers") and tar `DeprecationWarning`s in logs are harmless.
- PyTorch >= 2.6: checkpoints must store plain-Python configs (handled; regression test exists).
- A checkpoint only loads with the code and config it was trained with; note the commit and run name in the log.
- Never commit tokens, datasets, or checkpoints. Delete old GitHub tokens you no longer use.
- Using 2 Colab accounts doubles free GPU time, but **never train two runs with the same `run_name`**.

---

# Part B. Project state

## B1. Definitions we use (do not change silently: they define our results)

- **Frame score:** mean of the top-k (k=10) patch prediction errors of the current frame, z-scored with the mean/std of held-out
  **normal** source-dataset videos, then smoothed with a **trailing** (causal) window of 5 frames.
- **Arming rule:** the first `clip_len` (8) frames of each video use replicate-padded history that the model never saw in training, so the detector is
  "not armed": alarms are suppressed and those frames are excluded from AUC and from the normal-footage hours.
- **Alarm threshold:** the 99th percentile of normal validation scores; fixed from the source dataset in zero-shot tests. Optional persistence
  (`min_consecutive`) counts toward the delay.
- **Validation set:** 10% of the normal *training* videos, held out, evenly spaced (Ped2: `Train001`, `Train016`; ShanghaiTech about 33 videos). Used only for the normalizer and threshold.
- **Time-to-detection:** frames between the annotated onset and the first alarm at or after the onset. An alarm *before* the onset is a false alarm,
  not a negative delay. Segments with no alarm are missed. **Segments that start inside the first 8 frames are excluded from delay statistics**
  (still counted in the detection rate). On Ped2 this removes 7 of 12 segments, leaving 5 genuine onsets.
- **Segment:** a continuous run of anomalous frame labels. Our converters count each run as one segment, which gives more segments than the
  "events" quoted in the dataset papers (Avenue 74 vs about 47, ShanghaiTech 194 vs 130). Say so in the report.
- **False alarm:** a rising edge of the alarm signal on normal footage; reported as a count and per hour of normal footage (very noisy on Ped2: only about 32 s of normal test footage).
- **AUC variants:** causal micro/macro (our main numbers) and a per-video-normalized micro AUC (not causal) reported only to compare with published work.
- **Pixel AUC** (all frames pooled) is dominated by easy background pixels and is **not comparable with the literature**. Treat it as relative only.
- **The sweep script uses test labels. It is for analysis, never for choosing the reported operating point.**

## B2. Status, remaining work and open decisions

### Phases

| Phase | Content | Status |
|---|---|---|
| 0 | Repo, config, Lightning skeleton, Colab workflow | Done |
| 1 | Data pipeline | **Done for Ped2, Avenue, ShanghaiTech** (converted, verified on the real files). UCF-Crime converter written and unit-tested on fake data, **not yet run on the real dataset** |
| 2 | Evaluation harness + U-Net baseline | Done |
| 3 | Spatial Transformer branch | Done (trained and evaluated on Ped2) |
| 4 | Temporal branch (optical flow) + cross-attention fusion | Done (trained and evaluated on Ped2). Works only with the skip path (Phase 4c) |
| 5 | Memory bank + L_recon, L_mem, L_compact | Done (trained and evaluated once on Ped2): no measurable effect |
| 6 | Training on all three datasets | **Ped2 done. Avenue and ShanghaiTech not trained yet** |
| 7 | Localization heatmaps | Pixel AUC from the error maps is computed. Heatmap panels (`evaluate.py --localize`) are written and unit-tested but **not yet run on a real checkpoint**; bounding boxes not built |
| 8 | Protocol B zero-shot + error analysis | Evaluation code supports `--source`, and `scripts/error_analysis.py` (written and unit-tested on synthetic scores) explains failures after a run; **no Protocol B run yet** |
| 9 | Ablations, backbone and efficiency studies | Partly (see below); the rest to do |
| 10 | Demo (Streamlit or FastAPI + React) and report | To do |

### Done

- Repo, config system, Lightning training with automatic resume from Drive, Colab workflow, unit tests (65 expected).
- Three datasets converted to one common format and verified (statistics in C2). Ped2 was verified earlier; the Avenue and ShanghaiTech previews (`results/preview_<ds>.png` on Drive) still need a visual check that the masks sit on the right objects.
- Causal evaluation harness: frame AUC (causal and published-style), pixel AUC, time-to-detection with onset/arming rules, false alarms per hour, params/FLOPs/FPS, per-video table, curves, operating-point sweep.
- Models: copy-last-frame baseline, U-Net, spatial ViT, dual-branch (spatial ViT + divided space-time temporal branch on optical flow + bidirectional cross-attention), memory bank, full-resolution skip decoder.
- Diagnosis and fix of the "Transformers stuck at the copy baseline" problem (B3, finding 1).
- Ped2 comparison of all models with the same recipe, plus the memory-bank control experiment.

### Remaining (suggested order)

1. **ShanghaiTech Protocol A:** train U-Net and spatial ViT (+skip) with `data.target_stride=16 train.max_epochs=10`, evaluate. The dual model needs a flow cache for about 315,000 frames (estimated 40 to 60 min per session): decide after the first two.
2. **Avenue Protocol A:** U-Net and dual (+skip), 6 epochs, flow with `python -m vad.data.flow avenue`.
3. **Protocol B:** ShanghaiTech-trained models evaluated zero-shot on Ped2 and Avenue (threshold fixed from ShanghaiTech). Then convert a subset of UCF-Crime test videos (frame stride chosen so effective fps is comparable) and evaluate on it. Run `scripts/error_analysis.py` on each of these runs and write up the error analysis (domain shift vs different definition of "anomaly").
4. **Memory bank:** decide between (a) a quick test that zeroes the memory output at inference to see whether the decoder uses it at all, (b) weakening the skip path so the memory must carry more, (c) reporting the null result as an ablation. Tune the loss weights only if (a) shows the memory is used.
5. **Ablations** (same recipe for all): spatial-only vs dual (have ViT+skip vs dual on Ped2), flow vs frame-difference input (`model.temporal_input`), cross-attention vs concatenation (not implemented), each loss term, skip on/off, clip length and resolution (efficiency study).
6. **Backbone study** (ResNet-50 vs ViT vs Swin vs DINOv2 via timm): not implemented; the current ViT is written from scratch.
7. **Seeds:** repeat the key runs with 2 to 3 seeds so we can state how big the noise is.
8. **Localization figures:** run `--localize` on the best models (Ped2, Avenue, ShanghaiTech), choose qualitative examples (good and bad), and optionally add bounding boxes.
9. **Literature comparison table** (published AUCs for MemAE, future-frame prediction, and the Transformer methods named in the proposal), clearly separating causal numbers from published-style per-video-normalized numbers.
10. **Demo and report.**

### Open decisions

- Reporting operating point (percentile and persistence) must be fixed on validation data before final numbers.
- Whether to build the ShanghaiTech flow cache or use frame differences (`temporal_input=diff`) for large datasets.
- Frame rates: Ped2 10 fps is an assumption; ShanghaiTech test frames are folders of images, so 24 fps is an assumption (training videos report 24 or 25); Avenue 25 fps is read from the files. Delays in seconds inherit this.

## B3. Results so far and deviations from the proposal

All "_sa" runs: lr 1e-3, cosine schedule, 40 epochs unless noted. Test = 12 videos; delay is over the 5 genuine onsets; detection is 11/12 segments in every run except the old baseline (a separate earlier evaluation, reported as 12/12); false alarms are on about 32 s of normal footage (36 s for the old baseline).

| Run | Frame AUC micro / macro | Published-style AUC | Pixel AUC | Delay mean / median (frames) | False alarms | Params | FPS |
|---|---|---|---|---|---|---|---|
| U-Net (lr 1e-3) | **0.906 / 0.970** | 0.953 | 0.988 | **33.6 / 19** | 1 | 1.9 M | 204 |
| Spatial ViT + skip | 0.884 / 0.945 | 0.937 | 0.983 | 39.6 / 36 | 1 | 7.2 M | 140 |
| Dual branch + skip | 0.886 / 0.956 | 0.935 | 0.984 | 38.8 / 26 | 1 | 11.7 M | 53 |
| Dual + skip, 15 epochs (control) | 0.867 / 0.941 | 0.923 | 0.982 | 37.8 / 28 | 1 | 11.7 M | about 70 |
| Dual + skip + memory, 15 epochs | 0.867 / 0.940 | 0.920 | 0.982 | 37.8 / 28 | 1 | 12.1 M | about 70 |
| Old U-Net (lr 1e-4, constant LR) | 0.870 / 0.933 | 0.901 | 0.985 | about 42 (before the delay fix) | 8 | 1.9 M | about 270 |

Findings:
1. **Transformers need a full-resolution path.** Predicting the change between frames at 16x16-patch resolution cannot beat copying the last frame (`scripts/diagnose_floor.py`: skill -0.004; 97% of the loss is the fine-detail gradient term). Without `model.skip=true` the ViT and dual models sat at skill 0 for every learning rate. With the skip path they learn (overfit test +0.35 / +0.42, validation skill +0.28 to +0.30). **The skip path is a deviation from the proposal's architecture and must be disclosed.**
2. **The old baseline was under-trained.** Raising the U-Net learning rate to 1e-3 with a cosine schedule moved AUC from 0.870 to 0.906 and false alarms from 8 to 1. Use the new U-Net in all final tables.
3. **The proposal's hypothesis is not supported on Ped2 yet.** The Transformer models are neither earlier nor more accurate than the U-Net, and the dual model is about 4x slower. The temporal branch gives no gain over spatial-only (0.886 vs 0.884, noise).
4. **Memory bank: no effect.** Same recipe with and without memory gives identical AUC (0.867), delay, and false alarms. Likely cause (untested): the skip path hands the decoder the last frame and the latest frame difference, so it bypasses the memory. The AUC drop from 0.886 to 0.867 is from training 15 instead of 40 epochs, not from the memory.
5. **Caution:** one seed, 12 test videos, 5 genuine onsets, threshold from 2 validation videos. Differences below about 0.02 AUC or 10 frames of delay are not interpretable yet. ShanghaiTech (about 33 validation videos, 107 test videos) will be far more reliable.
6. Older observations on the first baseline: 8 false alarms did not go away with onset tolerances up to 5 frames; Test001, Test007 and Test012 have the lowest AUC and slowest detections (cause not yet understood: look at `curves.png`); a threshold/delay trade-off clearly exists (fewer false alarms means misses and later alarms).

### Deviations from the proposal (to state in the report)

- Decoder has a **full-resolution convolutional skip path** (last frame and latest frame difference); the proposal describes a token-only decoder.
- **Farneback** optical flow instead of RAFT (RAFT was "later"); a frame-difference input option exists.
- Prediction loss is intensity (MSE) + gradient loss; the optional **adversarial term is not implemented**.
- The spatial ViT is **written from scratch** (no pretrained weights); Swin and DINOv2 backbones are not wired yet.
- "Cross-attention vs concatenation" ablation switch is not implemented.
- Segment counts differ from the datasets' "event" counts (B1).

## B4. Experiment log

| Date | Who | run_name | What / config change | Frame AUC (micro causal) | Delay (genuine onsets) | False alarms | Notes |
|---|---|---|---|---|---|---|---|
| Nov 2026 | | ped2_unet_baseline | U-Net, 40 epochs, constant LR, lr 1e-4 | 0.870 | mean about 42 frames (before refresh) | 8 / 32 s | old baseline: under-trained, do not use in final tables |
| Nov 2026 | | sanity_lr_scan | sanity_overfit, 32 clips, 600 steps, AMP | n/a | n/a | n/a | copy loss 0.00849. U-Net lr 1e-4 skill -0.03, 1e-3 +0.21. spatial_vit / dual_branch (no skip): skill about 0 at every lr up to 3e-3 |
| Nov 2026 | | diagnose_floor | perfect change predicted only at 16x16 resolution | n/a | n/a | n/a | skill -0.004: token-only decoder cannot beat copy-last-frame (gradient loss is 97% of the loss) |
| Nov 2026 | | sanity_skip_scan | model.skip=true, lr 1e-3, 32 clips | n/a | n/a | n/a | spatial_vit +0.354, dual_branch +0.418 (overfit test only) |
| Nov 2026 | | ped2_unet_lr1e3_sa | U-Net, lr 1e-3, cosine, 40 epochs (best ckpt epoch 28) | 0.906 (macro 0.970) | mean 33.6, median 19 | 1 / 32 s | 1.9M params, 204 FPS. Fair baseline for all later tables |
| Nov 2026 | | ped2_vit_skip_sa | spatial_vit, skip=true, head_init=small, lr 1e-3, cosine | 0.884 (macro 0.945) | mean 39.6, median 36 | 1 / 32 s | 7.2M params, 140 FPS |
| Nov 2026 | | ped2_dual_skip_sa | dual_branch, skip=true, flow, head_init=small, lr 1e-3, cosine | 0.886 (macro 0.956) | mean 38.8, median 26 | 1 / 32 s | 11.7M params, 53 FPS. Single seed: differences of this size are within noise |
| Nov 2026 | | ped2_dual_skip_mem_e15_sa | dual_branch, skip=true, memory=true (256 slots), cosine, 15 epochs, lambdas 0.1 / 0.0002 / 0.1 | 0.867 (macro 0.940) | mean 37.8, median 28 | 1 / 32 s | 12.1M params. Val skill +0.281 |
| Nov 2026 | | ped2_dual_skip_e15_sa | same without memory (control), 15 epochs | 0.867 (macro 0.941) | mean 37.8, median 28 | 1 / 32 s | Val skill +0.279. Identical to the memory run: memory had no measurable effect |
| Nov 2026 | | (data) avenue, shanghaitech | converted, packed, verified | n/a | n/a | n/a | statistics in C2 |
| | | | | | | | |

## B5. Changelog

- 30 Nov 2026: **Fixed an out-of-memory crash when training on ShanghaiTech** (`DataLoader worker ... killed by signal: Killed` in epoch 1, both the U-Net and ViT runs, no checkpoint saved). Cause: every training video kept up to 64 decoded frames in RAM, per worker; 330 videos x 2 workers exceeded Colab's 12.7 GB. `TrainClips` now uses a 12-frame cache (regression test added). Ped2 and Avenue were never affected (16 videos).
- 30 Nov 2026: Merged a teammate's contributions: heatmap panels (`evaluate.py --localize`, `vad/eval/plots.py`) and the Protocol B error-analysis tool (`vad/eval/error_analysis.py`, `scripts/error_analysis.py`), plus `myvenv/` in `.gitignore`. Changes on merge: localization panels are now written video by video (keeps RAM flat on ShanghaiTech instead of holding every video's error maps); error analysis reuses `alarm_signal` so its alarm rule cannot drift from the evaluation; fixed an inconsistent expected value in `test_localization_plot_is_score_selected_and_writes_png` (the function was right, the test was wrong). Neither feature has been run on a real checkpoint yet.
- 29 Nov 2026: Merged the former HANDOVER.md into `docs/PROJECT_GUIDE.md` (Parts A and B) and rewrote the README. Avenue and ShanghaiTech converted and packed. Phase 5 memory bank trained once on Ped2 (no effect); control run added. Ped2 comparison of all models completed.
- Nov 2026 (Phase 5): `vad/models/memory.py` (sparse-addressing memory bank), L_recon / L_mem / L_compact, `model.memory`, `train.lambda_*`.
- Nov 2026 (Phase 4c): LR scan showed spatial_vit and dual_branch stay at the copy-last-frame baseline at every LR (U-Net does not). Added `model.skip=true` (full-resolution conv skip path into the decoder, UNETR-style) and `scripts/diagnose_floor.py`. Decoder attribute names changed (`head.*`), so old spatial_vit checkpoints no longer load.
- Nov 2026: Phases 0-3 built; Ped2 prepared and verified; U-Net baseline evaluated; delay metric corrected for segments starting at video start.

---

# Part C. Reference

## C1. Repository reference

### Top level

| File | Contents |
|---|---|
| `README.md` | Short overview, status, quick start |
| `docs/PROJECT_GUIDE.md` | This file: how to work on the project, current state and results, reference for every file |
| `train.py` | Training entry point. Builds data loaders and the Lightning module, keeps `last.ckpt` plus the best checkpoint (by `val/loss`) in `checkpoints/<run_name>/`, resumes automatically when the folder already has `last.ckpt`. `--smoke` runs 2 epochs on dummy data. Prints the final `val/skill` and warns if it is below 0.05 |
| `configs/default.yaml` | Every setting (C8) |
| `requirements.txt` | torch, torchvision, pytorch-lightning, omegaconf, timm, opencv-python-headless, albumentations, scikit-learn, torchmetrics, scipy, tensorboard, tqdm, pytest, matplotlib |
| `conftest.py` | Empty file; its presence puts the repo root on pytest's import path |
| `.gitignore` | Excludes `*.ckpt`, `outputs/` (local runs and data), `__pycache__/`, `.ipynb_checkpoints/` |
| `notebooks/colab_setup.ipynb` | The original Phase 0 Colab notebook (mount Drive, clone, install, smoke test, resume test). The cells in A2 are the current ones |

### `vad/data/`

| File | Contents |
|---|---|
| `common.py` | The on-disk contract (C2): `VideoMeta`, paths for videos and flow, `list_videos`, `segments_from_labels`, `split_train_val` (10% of normal training videos held out, evenly spaced), `clip_frame_indices` (causal clip with replicate padding at the start), `train_targets` (valid target frames, with `target_stride`) |
| `prepare.py` | Raw dataset -> common layout converters for `ped2`, `avenue`, `shanghaitech`, `ucf_crime`; `pack` (processed data -> one tar on Drive) and `unpack` (tar -> local disk). The docstring lists the raw folder layouts each converter expects |
| `clips.py` | `VideoStore`: numpy-only access to one video: causal clips, flow, labels, masks |
| `flow.py` | Farneback optical flow on 128x128 gray frames, quantised to uint8, cached on local disk; CLI `python -m vad.data.flow <dataset>` |
| `datasets.py` | Torch wrappers: `TrainClips` (clip, target, optional flow), `EvalVideo` (one sample per frame of a test video), `build_train_val` |
| `dummy.py` | Random clips for the smoke test |

### `vad/models/`

| File | Contents |
|---|---|
| `__init__.py` | `build_model(cfg)`: registry of `copy_last`, `unet`, `spatial_vit`, `dual_branch`, `dummy` |
| `copy_last.py` | Zero-parameter baseline: predicts the last input frame. Every learned model is judged against it |
| `unet.py` | Convolutional U-Net predictor (early fusion over the clip) |
| `vit.py` | From-scratch Vision Transformer pieces: `Attention` (can keep attention maps), `Block`, `SpatialBranch` (patch embedding + blocks), `CrossAttention` |
| `spatial_predictor.py` | `spatial_vit`: spatial branch over the stacked last frames + `TokenDecoder` |
| `temporal.py` | Temporal branch: divided space-time attention over motion tokens (optical flow and/or frame differences) |
| `dual_predictor.py` | `dual_branch`: spatial ViT on the last frame + temporal branch, bidirectional cross-attention fusion, optional memory bank, `TokenDecoder` |
| `decoder.py` | `TokenDecoder` (token grid -> pixels by transposed-conv stages), `HiResSkip` (full-resolution conv pyramid on the last frame and latest frame difference), `skip_input`, `init_head` |
| `memory.py` | `MemoryBank`: sparse prototype addressing and the L_mem / L_compact terms |
| `losses.py` | `gradient_loss` (gradient-difference term of L_pred) |
| `dummy.py` | Tiny conv predictor for smoke tests |

### `vad/eval/`

| File | Contents |
|---|---|
| `scoring.py` | Numpy-only causal scoring: patch pooling, top-k mean, `Normalizer` (fit on normal validation videos), causal smoothing, threshold choice, alarm signal |
| `metrics.py` | Frame AUC (micro, macro, per-video-normalised), pixel AUC accumulator, time-to-detection, false alarms |
| `report.py` | Turns raw scores into the full metric dictionary |
| `sweep.py` | Operating-point sweep (threshold, smoothing, persistence vs delay and false alarms); analysis only |
| `plots.py` | Score curves per video, the trade-off plot, and the localization panels (`select_localization_frames` picks time-spaced high-score frames from the model score only; `plot_localization_panels` draws frame + prediction-error heatmap, with ground-truth mask contours as context) |
| `error_analysis.py` | Post-hoc diagnostics on saved scores with the same normalizer, smoothing, persistence and threshold as the evaluation: one row per video and per anomaly segment (missed onsets, carry-over alarms, false alarms, score peaks). Never retunes |
| `runner.py` | Torch side: run a model over a video and produce patch-error maps, speed benchmark (FPS) |

### `vad/utils/` and `vad/lit_module.py`

| File | Contents |
|---|---|
| `paths.py` | Colab-aware paths: persistent (Drive) vs local (`/content/data`) |
| `seed.py`, `schedule.py` | Seeding; linear warm-up + cosine learning-rate schedule |
| `lit_module.py` | Lightning module: loss = MSE + `gdl_weight` x gradient loss (plus the Phase 5 terms when `model.memory=true`), AdamW, optional schedule, logs `val/loss` and `val/skill` |

---

## C2. Data

### On-disk contract (every dataset after conversion)

```
processed/<dataset>/<split>/<video_id>/
    meta.json        frame count, fps, original size
    frames/000000.jpg ...   3-channel frames resized to 256x256
    labels.npy       uint8 [T] frame labels                 (test split)
    masks.npz        uint8 [T,256,256] pixel masks          (test split, when available)
flow/<dataset>/<split>/<video_id>.npy     uint8 flow cache, local disk only, built by vad.data.flow
```
Frames are resized from 256 to `data.img_size` (224) on load, so the patch grid is 14x14 (patch 16). Grayscale datasets are replicated to 3 channels.

### Samples

- **Training:** `clip` = frames t-8..t-1 (`[8,3,H,W]`), `target` = frame t, optional `flow` (`[7,2,128,128]`). A clip never contains frame t or later.
- **Evaluation:** one sample per frame of a test video; the first frames use replicate-padded history. Scoring is therefore causal by construction.
- **Validation split:** 10% of the normal training videos are held out, evenly spaced. They fit the score normalizer and the alarm threshold and are never trained on.

### Datasets

| Dataset | Raw source | Train / test | fps | Notes |
|---|---|---|---|---|
| UCSD Ped2 | `UCSDped2/{Train,Test}` image folders + `*_gt` masks | 16 / 12 videos, 2,010 test frames | 10 (assumed) | Grayscale, small; fastest development set |
| CUHK Avenue | `Avenue_Dataset.zip` (videos) + `ground_truth_demo.zip` (`*_label.mat`, field `volLabel`) | 16 / 21 videos, 15,328 / 15,324 frames | 25 (from files) | 3,712 anomalous frames (24.2%), 74 segments, mean length 50 frames |
| ShanghaiTech | `splits.zip` -> 7-part `shanghaitech.tar.gz` -> `training/videos`, `testing/{frames,test_frame_mask,test_pixel_mask}` | 330 / 107 videos, 274,515 / 40,791 frames | train 24 or 25, test 24 (assumed) | 17,326 anomalous frames (42.5%), 194 segments, mean length 89 frames |
| UCF-Crime | test videos (`*.mp4`) + `Temporal_Anomaly_Annotation*.txt` | evaluation only | from files | Converter has `--stride`, `--max-anomalous`, `--max-normal`; not yet run on the real data |

### Converting a dataset

```
python -m vad.data.prepare prepare <dataset> --raw /content/data/raw    # raw -> processed (local disk)
python -m vad.data.prepare pack <dataset>                               # processed -> tar on Drive (once)
python scripts/verify_dataset.py <dataset>                              # counts, fps, anomaly stats, mismatch check, preview image
python -m vad.data.prepare unpack <dataset>                             # every new session
```
The converters search `--raw` recursively. A "segment" is one continuous run of anomalous labels (so counts are higher than the datasets' event counts).

### Optical flow

`python -m vad.data.flow <dataset>` computes Farneback flow for every video and stores uint8 arrays on local disk. It is needed by `dual_branch` with `model.temporal_input=flow|both` and `data.flow_mode=precomputed`, and must be rebuilt every session. `model.temporal_input=diff` uses frame differences instead and needs no flow.

---

## C3. Models and losses

**Interface (the contract for new models):** `model(clip, flow=None) -> predicted next frame`, `clip` shaped `[B, T, 3, H, W]` (the T frames before the target), output `[B, 3, H, W]`. Register new models in `vad/models/__init__.py`. All models follow it. Transformer models predict the **change** from the last frame (`residual: true`).

| Model | Description | Params (Ped2 config) | Inference speed (T4) |
|---|---|---|---|
| `copy_last` | Predicts the last frame. Zero parameters | 0 | n/a |
| `unet` | Conv U-Net over the stacked clip, `base_channels: 32` | 1.9 M | about 200 FPS |
| `spatial_vit` | ViT (embed 256, depth 6, 8 heads, patch 16) on the last `spatial_frames` frames stacked in the patch embedding, conv decoder | 7.2 M with skip | about 140 FPS |
| `dual_branch` | Spatial ViT on the last frame + temporal branch (2 divided space-time attention blocks over flow/difference tokens) + 2 bidirectional cross-attention fusion blocks + decoder | 11.7 M (12.1 M with memory) | about 53 to 79 FPS |

**Skip path (`model.skip=true`).** A small conv pyramid on the last frame and the latest frame difference feeds every decoder stage at full resolution. Without it the token-only decoder cannot reproduce the fine detail that dominates the loss and stays at the copy-last-frame baseline (`scripts/diagnose_floor.py`). Required for `spatial_vit` and `dual_branch`.

**Head init (`model.head_init`).** `zero` starts exactly at copy-last-frame but starves the rest of the network of gradient at first; `small` (std 0.01) starts near it with gradients flowing. Use `small` with the skip path.

**Memory bank (`model.memory=true`, `dual_branch` only).** Between fusion and decoder every token is re-expressed as a sparse combination of `mem_slots` (256) learned prototypes: cosine similarity with temperature `mem_tau`, softmax, hard shrinkage of weights below `mem_shrink/slots`, renormalisation. An auxiliary decoder (no skip) must rebuild the last frame from the memory output.

**Loss.**
`L = L_pred + lambda_recon x L_recon + lambda_mem x L_mem + lambda_compact x L_compact`
- `L_pred` = MSE + `gdl_weight` x gradient-difference loss (next frame vs prediction).
- `L_recon` = MSE of the auxiliary reconstruction of the last frame (memory models only).
- `L_mem` = entropy of the addressing weights (sparsity).
- `L_compact` = pulls each token toward its nearest prototype and the prototype toward the token.
The last three exist only in training and only with memory on. Validation loss and `val/skill` use `L_pred` only, so runs stay comparable.

**`val/skill`** = 1 - (validation loss of the model) / (validation loss of copying the last frame), computed on held-out normal videos. 0 means no better than copying. Reference values on Ped2: the dual branch reaches +0.28 to +0.30.

---

## C4. Training

`python train.py key=value ...` merges overrides into `configs/default.yaml`. Checkpoints (`last.ckpt` plus the best by `val/loss`) and TensorBoard logs go to Drive; the same `run_name` resumes. Mixed precision (16-mixed) and 2 data-loader workers are the Colab defaults.

Recipe used for all comparable runs: `train.lr=1e-3 train.scheduler=cosine` (warm-up 300 steps). The defaults in the config (lr 1e-4, no scheduler) are older and under-train the models.

Large datasets: `data.target_stride=N` trains on every N-th target frame (consecutive frames are nearly identical), and `train.max_epochs` should be lowered. ShanghaiTech with stride 16 is about 1,000 steps per epoch.

---

## C5. Evaluation

`python scripts/evaluate.py --ckpt <run folder | .ckpt | copy> --dataset <target> [--source <train dataset>] [--plots] [--localize] [--localization-count 6] [--name N] [--batch-size 32]`

Pipeline: model predicts each frame -> squared error map pooled to the 14x14 patch grid -> frame score = mean of the top-10 patch errors -> z-score with the normalizer fitted on normal validation videos of the **source** dataset -> causal trailing smoothing (5 frames) -> alarm when the score exceeds the 99th percentile of normal validation scores. With `--source` different from `--dataset` (Protocol B) the normalizer and threshold stay fixed from the source.

Output folder `results/eval/<run>_<source>_to_<target>/`:

| File | Contents |
|---|---|
| `metrics.json` | All metrics: frame AUC (causal micro/macro, published-style), pixel AUC, detection rate, delay statistics with tolerance sensitivity, false alarms, params/FLOPs/FPS |
| `per_video.csv` | One row per test video: `video, frames, auc, segments, segment_starts, detected, delay_frames, censored, false_alarms` |
| `normalizer.json` | Mean and std of the normal validation scores used for z-scoring |
| `scores.npz` | Raw per-frame scores (input for the sweep script) |
| `curves.png` | Score curves with labels and threshold (only with `--plots`) |
| `localization/<video>.png` | Only with `--localize`: for each test video, the most suspicious time-spaced frames (chosen from the model score only, never from labels or masks) with the per-pixel next-frame prediction-error heatmap, ALARM and label in the title, and cyan ground-truth contours when masks exist. The heatmap is the prediction error, so it works for every model |
| `error_by_video.csv`, `error_by_segment.csv` | Written later by `scripts/error_analysis.py` |

The console output ends with a `RESULTS` block; that block is what to paste when asking for help.

---

## C6. Scripts

| Script | Use |
|---|---|
| `evaluate.py` | Full evaluation (C5) |
| `verify_dataset.py <ds> [--n-preview N]` | Dataset statistics, label/mask consistency check, preview image with masks in red |
| `error_analysis.py --eval-dir <eval folder>` | Reads `metrics.json`, `normalizer.json` and `scores.npz` of a finished evaluation and writes `error_by_video.csv` and `error_by_segment.csv` (first alarm, delay, carry-over, peak score per segment). Uses labels only to describe errors |
| `sweep_operating_points.py --scores <scores.npz> [--tolerance T]` | Delay/false-alarm trade-off over thresholds, smoothing and persistence; writes `sweep.csv`, `tradeoff.png`. Uses test labels: analysis only |
| `sanity_overfit.py [--steps 400] [--lr a,b,c] [--n 32] [--amp]` | Trains on a few real clips and reports whether a model can beat copy-last-frame at all, per learning rate. Config overrides (`model.name=...`) are accepted |
| `diagnose_floor.py [--n 256]` | Measures the best loss achievable if the frame change is predicted perfectly only down to 16x16, 8x8, ... resolution (explains why the token-only decoder fails) |

---

## C7. Tests

`python -m pytest -q tests` (about 75 s on Colab; about 69 expected after the error-analysis and cache tests were added: pytest prints the exact number, update this line when you run it). All use synthetic data.

| File | Covers |
|---|---|
| `test_data.py` | Converters run on fake raw datasets in the expected layouts, causal clip indices (a clip never touches frame t), train/val split, flow cache equals online flow |
| `test_eval.py` | Causal scoring, normalizer, alarm rule, time-to-detection rules (onset, arming, false alarms), AUC variants, localization frame selection and panel, error analysis, sweep (23 tests, numpy/matplotlib only) |
| `test_torch_parts.py` | Model shapes and ranges, copy-last-frame at initialisation, gradients reach every branch, skip path, memory bank, Lightning step, checkpoint loading under PyTorch >= 2.6 |

Run them before every push. The four memory-bank tests were added after the last confirmed full run on Colab (61 passed).

---

## C8. Config reference (`configs/default.yaml`)

| Key | Default | Meaning |
|---|---|---|
| `seed` | 42 | Random seed |
| `run_name` | null | Checkpoint folder name (null = `<dataset>_<model>`); same name resumes |
| `data.dataset` | ped2 | ped2, avenue, shanghaitech, ucf_crime |
| `data.img_size` | 224 | Input size (stored at 256) |
| `data.clip_len` | 8 | Input frames before the target |
| `data.target_stride` | 1 | Train on every n-th target frame |
| `data.val_fraction` | 0.1 | Normal training videos held out for normalizer and threshold |
| `data.batch_size` / `num_workers` | 16 / 2 | Loader settings (Colab has about 2 cores) |
| `data.flow_mode` / `flow_size` | none / 128 | none, precomputed, online; flow resolution |
| `model.name` | unet | unet, spatial_vit, dual_branch, dummy (and `copy_last` for evaluation) |
| `model.base_channels` | 32 | U-Net width |
| `model.patch`, `embed_dim`, `depth`, `heads`, `mlp_ratio` | 16, 256, 6, 8, 4.0 | Spatial ViT |
| `model.spatial_frames` | 8 | Frames stacked in the spatial patch embedding (spatial_vit) |
| `model.residual` | true | Predict the change from the last frame |
| `model.skip` | false | Full-resolution skip path (needed by the Transformer models) |
| `model.head_init` | zero | zero or small |
| `model.dual_spatial_frames`, `depth_temporal`, `depth_fusion` | 1, 2, 2 | Dual-branch sizes |
| `model.temporal_input` | flow | flow, diff or both |
| `model.flow_scale` | 12.0 | Flow normalisation |
| `model.memory`, `mem_slots`, `mem_shrink`, `mem_tau` | false, 256, 2.0, 0.1 | Memory bank |
| `train.max_epochs` | 40 | Epochs |
| `train.lr`, `weight_decay` | 1e-4, 1e-5 | Optimiser (use lr 1e-3) |
| `train.scheduler`, `warmup_steps` | none, 300 | none or cosine |
| `train.gdl_weight` | 1.0 | Weight of the gradient loss inside L_pred |
| `train.lambda_recon`, `lambda_mem`, `lambda_compact` | 0.1, 0.0002, 0.1 | Phase 5 loss weights (untuned) |
| `train.precision`, `grad_clip`, `accumulate_grad_batches` | 16-mixed, 1.0, 1 | Training stability and memory |
| `eval.patch`, `topk`, `smooth` | 16, 10, 5 | Patch size, top-k patches per frame, causal smoothing window |
| `eval.thr_percentile`, `min_consecutive` | 99.0, 1 | Alarm rule |
| `eval.tolerances` | [0, 5, 10, 20] | Onset tolerances (frames) for the delay sensitivity analysis |
| `eval.map_sigma`, `pixel_samples` | 4.0, 300000 | Error-map smoothing and pixel AUC sampling |
| `paths.drive_root`, `local_root` | `/content/drive/MyDrive/vad_project`, `/content/data` | Persistent and local roots |

---

## C9. Google Drive layout

`MyDrive/vad_project/` (shared; teammates add it as a shortcut named `vad_project` in My Drive, Editor access)

| Folder | What is in it |
|---|---|
| `archives/` | `ped2_processed.tar`, `avenue_processed.tar` (0.90 GB), `shanghaitech_processed.tar` (8.14 GB) |
| `raw/` | Original downloads: `Avenue_Dataset.zip`, `ground_truth_demo.zip`, `splits.zip` (ShanghaiTech, about 7 GB). Safe to delete once the processed tars exist |
| `checkpoints/` | One folder per run (`ped2_unet_lr1e3_sa`, `ped2_vit_skip_sa`, `ped2_dual_skip_sa`, `ped2_dual_skip_e15_sa`, `ped2_dual_skip_mem_e15_sa`, and older superseded runs). Each has `last.ckpt` and the best checkpoint |
| `logs/` | TensorBoard logs |
| `results/` | `eval/<run>_<source>_to_<target>/` evaluation folders and `preview_<dataset>.png` |

Drive space is limited (15 GB free tier, counted against the folder owner): the three processed tars are about 9 GB, and dual-branch checkpoints are large, so prune old checkpoints and delete `raw/` once the tars exist.

Local disk (`/content/data`, lost when the session ends): `raw/`, `processed/<dataset>/`, `flow/<dataset>/`.

---

## C10. Glossary

- **Causal:** a frame's score uses only that frame and earlier frames.
- **Time-to-detection (Δt):** frames from the annotated anomaly onset to the first alarm at or after it.
- **Arming rule:** the first 8 frames of a video are scored from padded history and are excluded from AUC, false-alarm hours and delay statistics.
- **Protocol A / B:** within-dataset test / zero-shot cross-dataset test with the threshold fixed from the source dataset.
- **Skill:** improvement of validation loss over copying the last frame (0 = no better).
- **Genuine onset:** an anomaly segment that starts after the arming window (on Ped2, 5 of 12 segments).
- **Published-style AUC:** AUC after per-video score normalisation (not causal); used only to compare with papers.
