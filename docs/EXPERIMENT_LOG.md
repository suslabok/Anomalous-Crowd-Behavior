# Experiment Log and Status

Single place for: what is done, what is pending, every result, and what lives on Drive.
Lives at `docs/EXPERIMENT_LOG.md` in the repo. Update it from VS Code only (commit and push), never from Colab, to avoid merge conflicts.
`docs/PROJECT_GUIDE.md` (Parts A and C) is the how-to and reference; status, results and the run log are kept only here, so they cannot drift apart.
Last updated: Dec 2 2026 (20-epoch ShanghaiTech U-Net recorded).

Rule: a number goes in the log only when it was printed by `evaluate.py` or `train.py`. Copy the RESULTS block.
Anything marked ASSUMED or PENDING must be confirmed before it appears in the report.

---

## 1. Status by phase

| Phase | Status | Notes |
|---|---|---|
| 0 Setup | Done | Colab + Drive + Lightning scaffold, auto-resume |
| 1 Data pipeline | Done | Ped2, Avenue, ShanghaiTech converted, packed, verified. UCF-Crime converter exists but is NOT run on real data |
| 2 Eval harness + baseline | Done | Causal scoring, delay, false alarms, copy-last baseline, U-Net baseline |
| 3 Spatial branch | Done | `spatial_vit` |
| 4 Temporal + fusion | Done | `dual_branch` (needs optical flow cache each session) |
| 5 Memory + losses | Done, null result on Ped2 | Memory with skip path gave no measurable effect |
| 6 Full training | Mostly done | All planned Protocol A runs finished (Ped2 all models, Avenue U-Net and dual, ShanghaiTech U-Net, ViT and dual). Longer ShanghaiTech schedule and seeds still open |
| 7 Scoring + localization | Mostly done | `--localize` and `error_analysis.py` added, only lightly tested on real checkpoints |
| 8 Protocol B | Partial | SHT to Ped2 and Avenue done for U-Net and ViT. Dual (needs source train flow, see gotchas) and UCF-Crime pending |
| 9 Ablations | Not started | |
| 10 Demo + report | Not started | |

---

## 2. Remaining work (in priority order)

Tick when done and add the result row in section 3.

- [x] R1. ShanghaiTech ViT Protocol A evaluation (done 30 Nov, row in 3.1)
- [x] R2. Avenue dual-branch: train 6 epochs and evaluate (`avenue_dual_skip_e6_sa`) (done 1 Dec, row in 3.1)
- [x] R3. ShanghaiTech dual-branch: build flow and train in the same session (`sht_dual_skip_s16_e10_sa`) (done 1 Dec, row in 3.1)
- [x] R4. Protocol B for the dual model (SHT to Ped2, Avenue) (done 2 Dec, rows in 3.2; needed the ShanghaiTech train flow)
- [ ] R5. Error analysis on the Avenue Protocol B runs (`scripts/error_analysis.py`)
- [ ] R6. UCF-Crime: convert a small subset (`--max-anomalous`, `--max-normal`, set `--stride` so effective fps is comparable), then Protocol B
- [x] R7. Longer ShanghaiTech schedule (done 2 Dec): 20 epochs of the U-Net (`sht_unet_s16_e20_sa`) raised validation skill from +0.069 to +0.108 but did NOT improve detection (causal AUC 0.658 vs 0.662, 34/194 segments in both). More epochs of this recipe are not the lever; see finding 9. Protocol B for the 20-epoch checkpoint was not rerun (expected to match, unverified). Open alternatives: scene-adaptive causal score normalization (finding 9, hypothesis), `target_stride=8`, different loss weights
- [ ] R8. Ablations on Ped2. DONE so far (15 epochs, rows in 3.1): skip on/off for the ViT and the dual model, and spatial-only (ViT) vs dual with skip. STILL TO DO: flow on/off, fusion type (the cross-attention vs concatenation switch is not implemented), loss terms. Memory is already a null result. Several of these are single-seed comparisons of differences under 0.01 AUC, so repeat them with seeds (R13) before drawing conclusions
- [ ] R9. Backbone study (ResNet-50 / ViT / Swin / DINOv2) and efficiency study
- [ ] R10. Localization figures for the report (`--localize` on Ped2 and Avenue only). The proposal (3.4) also mentions a mask or bounding box from the thresholded error map: not built, either build it or list it as dropped
- [ ] R11. Streamlit/FastAPI demo, export slim weights + config
- [ ] R12. Final report
- [ ] R13. Repeat the key runs with 2 to 3 seeds (all results are single seed, differences below about 0.02 AUC or 10 frames are noise)
- [ ] R14. Literature comparison table (published AUCs for autoencoder, future-frame prediction, MemAE and the Transformer methods named in proposal chapter 2), keeping causal numbers separate from published-style per-video-normalised ones. We have no autoencoder or published-method baseline of our own: copy-last and U-Net are the only baselines, so the proposal's "baseline comparison" rests on this table
- [ ] R15. Optional, "if time allows" in proposal 4.1: reverse Protocol B (for example Avenue to ShanghaiTech)

Housekeeping to confirm:
- [ ] Look at `preview_avenue.png` and `preview_shanghaitech.png` (do red masks sit on the right objects?)
- [ ] Run `pytest` once on Colab and record the real test count (docs say about 67, unconfirmed)
- [ ] Confirm frame rates: Ped2 10 fps (ASSUMED), ShanghaiTech test 24 fps (ASSUMED, train videos report 24/25), Avenue from files
- [ ] Check the "fitted on N normal videos" line in the Avenue run log (explains its 243 false alarms/hour, currently a hypothesis). The code supports it: Avenue has 16 training videos and `split_train_val` holds out `round(0.1 x 16)` = 2, the same as Ped2. The printed line is still the confirmation

---

## 3. Results

Delay is over detected segments with genuine onsets only. Read it together with the detection count.
All runs are single seed.

### 3.1 Protocol A (train and test on the same dataset)

| Run | Data | Config | Frame AUC micro / macro (causal) | Published-style AUC | Detected | Delay mean / median (frames) | False alarms | Notes |
|---|---|---|---|---|---|---|---|---|
| ped2_unet_lr1e3_sa | Ped2 | U-Net, lr 1e-3, cosine | 0.906 / 0.970 | 0.953 | 11/12 | 33.6 / n/a | 1 / 32 s | Val skill about +0.28 (from earlier summary) |
| ped2_dual_skip_e15_sa | Ped2 | dual, skip, no memory, 15 ep | 0.867 / 0.941 | 0.923 | 11/12 | 37.8 / 28 | 1 / 32 s | Pixel AUC 0.982. Val skill +0.279. Control for memory |
| ped2_dual_skip_mem_e15_sa | Ped2 | dual, skip, memory, 15 ep | 0.867 / 0.940 | n/a | 11/12 | 37.8 / 28 | 1 / 32 s | Val skill +0.281. Identical to no-memory run: memory had no measurable effect |
| ped2_dual_skip_sa | Ped2 | dual, skip, flow, 40 ep | 0.886 / 0.956 | 0.935 | 11/12 | 38.8 / 26 | 1 / 32 s | 11.7M params, 53 FPS. AUC gap to the 15-epoch runs came from training length, not memory |
| ped2_vit_skip_sa | Ped2 | spatial ViT, skip, lr 1e-3, cosine, 40 ep | 0.884 / 0.945 | 0.937 | 11/12 | 39.6 / 36 | 1 / 32 s | 7.2M params, 140 FPS. Pixel AUC 0.983 |
| ped2_dual_noskip_e15_sa | Ped2 | dual, NO skip, 15 ep (same recipe, ablation; CHECK exact command) | 0.867 / 0.889 | 0.885 | 11/12 | 28.8 / 20.0 | 7 / 32 s (783/hour) | Val skill +0.000: learned nothing, output equals copy-last-frame (see finding 3). 11.2M params, 82 FPS. The short delay comes from noise alarms, not detection quality |
| ped2_vit_skip_e15_sa | Ped2 | spatial ViT, skip, 15 ep (same recipe, ablation) | 0.859 / 0.929 | 0.914 | 11/12 | 44.6 / 35.0 | 2 / 32 s (224/hour) | Val skill +0.273. 7.2M params, 99 FPS. Pixel AUC 0.979 |
| ped2_vit_noskip_e15_sa | Ped2 | spatial ViT, NO skip, 15 ep (same recipe, ablation) | 0.867 / 0.889 | 0.885 | 11/12 | 28.8 / 20.0 | 7 / 32 s (783/hour) | Val skill -0.000: learned nothing. Metrics identical to the dual no-skip run to 4 decimals. 6.7M params, 175 FPS |
| ped2_unet_baseline | Ped2 | U-Net, lr 1e-4, constant LR, 40 ep | 0.870 / 0.933 | 0.901 | 12/12 (earlier evaluation, before the delay fix) | about 42 (before the delay fix) | 8 / 36 s | Under-trained. Do not use in final tables |
| copy_last, ped2_vit_spatial, ped2_dual (no skip) | Ped2 | see eval folders | FILL IN | | | | | Numbers are in `results/eval/<run>_ped2_to_ped2`. Transformers without skip sat at the copy baseline (val skill about 0) |
| avenue_unet_e6_sa | Avenue | U-Net, lr 1e-3, cosine, 6 ep | 0.861 / 0.858 | 0.843 | 43/74 (40 genuine onsets) | 11.8 / 3.0 | 31 / 459 s (243/hour) | Pixel AUC 0.938. 9 carry-over. Threshold likely from few normal videos (CHECK) |
| avenue_dual_skip_e6_sa | Avenue | dual, skip, precomputed flow, lr 1e-3, cosine, 6 ep | 0.867 / 0.875 | 0.836 | 49/74 (46 genuine onsets) | 12.5 / 4.5 | 33 / 459 s (259/hour) | Pixel AUC 0.937. Val skill +0.086. 11.7M params, 50 FPS. 7 carry-over. Tie with the Avenue U-Net within noise |
| sht_unet_s16_e10_sa | ShanghaiTech | U-Net, lr 1e-3, cosine, 10 ep, target_stride 16 | 0.662 / 0.795 | 0.715 | 34/194 (34 genuine onsets) | 42.3 / 13.5 | 5 / 945 s (19/hour) | Val skill +0.069. Pixel AUC 0.975 (not informative). About 70 min |
| sht_unet_s16_e20_sa | ShanghaiTech | U-Net, lr 1e-3, cosine, 20 ep, stride 16 (resumed once after a Colab quota cut at epoch 14) | 0.658 / 0.794 | 0.716 | 34/194 (34 genuine onsets) | 49.6 / 15.5 | 7 / 945 s (26.7/hour) | Val skill +0.108 (was +0.069 at 10 ep). Pixel AUC 0.975. No detection gain over the 10-epoch run. 2 carry-over |
| sht_vit_skip_s16_e10_sa | ShanghaiTech | spatial ViT, skip, same recipe | 0.678 / 0.792 | 0.708 | 38/194 (11 start in first 8 frames; 38 genuine onsets in delay stats) | 46.3 / 14.5 | 8 / 945 s (30.5/hour) | Val skill +0.139 (twice the U-Net's). Pixel AUC 0.979 (not informative). 7.2M params, 105 FPS. 4 carry-over |
| sht_dual_skip_s16_e10_sa | ShanghaiTech | dual, skip, precomputed flow, lr 1e-3, cosine, 10 ep, stride 16 | 0.679 / 0.792 | 0.710 | 40/194 (11 start in first 8 frames; 40 genuine onsets) | 45.4 / 15.0 | 9 / 945 s (34.3/hour) | Pixel AUC 0.980. Val skill +0.137. 11.7M params, 68 FPS. 5 carry-over. Tie with the ViT (0.679 vs 0.678) |

Ped2 rows above marked as filled in on 30 Nov were copied from the evaluated table in `docs/PROJECT_GUIDE.md` B3 (the former HANDOVER). Re-check them against the eval folders before they go in the report.

### 3.2 Protocol B (zero-shot from ShanghaiTech, threshold fixed from ShanghaiTech held-out normal videos)

| Source model | Target | Frame AUC micro / macro | Published-style | Detected | Delay mean / median | False alarms | Notes |
|---|---|---|---|---|---|---|---|
| sht_unet_s16_e10_sa | Ped2 | 0.803 / 0.878 | 0.837 | 0/12 | n/a | 0 / 32 s | Fixed threshold above all Ped2 scores |
| sht_unet_s16_e10_sa | Avenue | 0.882 / 0.877 | 0.840 | 26/74 (24 genuine) | 29.6 / 7.5 | 2 / 459 s (15.7/hour) | Above Avenue-trained U-Net AUC (0.861); not a clean comparison (different epochs, one seed) |
| sht_vit_skip_s16_e10_sa | Ped2 | 0.763 / 0.850 | 0.800 | 0/12 | n/a | 0 / 32 s | |
| sht_vit_skip_s16_e10_sa | Avenue | 0.872 / 0.868 | 0.828 | 27/74 (25 genuine) | 29.1 / 7.0 | 5 / 459 s (39.2/hour) | |
| sht_dual_skip_s16_e10_sa | Ped2 | 0.773 / 0.852 | 0.803 | 0/12 | n/a | 0 / 32 s | Same operating-point failure as U-Net and ViT |
| sht_dual_skip_s16_e10_sa | Avenue | 0.869 / 0.865 | 0.830 | 25/74 (23 genuine) | 29.9 / 8.0 | 6 / 459 s (47.1/hour) | No AUC drop vs the dual trained on Avenue (0.867), as with the U-Net |
| any | UCF-Crime | PENDING (R6) | | | | | |

### 3.3 Analysis-only runs (not reportable operating points)

| Analysis | Result | Reading |
|---|---|---|
| error_analysis + sweep, sht_unet to Ped2 | All 12 segments missed at the fixed threshold. Oracle sweep (uses test labels): 1/12 detected at 0 false alarms (delay 146); 5/12 at 1 false alarm (median delay 67.5); more false-alarm budget gives no more | Ped2 transfer fails on both the operating point and the scores themselves. 7/12 Ped2 segments start in the first 8 frames, so delay stats there are weak |

### 3.4 Findings so far (for the write-up)

1. Memory bank: no measurable effect on Ped2 once the skip path is present (identical AUC, delay, false alarms). One dataset, one seed, untuned loss weights, so report it as a null result for this design, not proof memory cannot help.
2. Transformer vs U-Net vs dual: no clear winner. The U-Net matched or beat the ViT on Ped2 Protocol A and on Protocol B to Ped2 and Avenue, with 1.9M vs 7.2M vs 11.7M (dual) parameters. On ShanghaiTech Protocol A the three are within 0.017 causal AUC (U-Net 0.662, ViT 0.678, dual 0.679) and the dual model matches the ViT to three decimals (identical macro AUC 0.792), so the temporal branch and flow add nothing measurable there. On Avenue Protocol A the dual model ties the U-Net (0.867 vs 0.861, published-style 0.836 vs 0.843). Differences below about 0.02 AUC are noise at one seed. Report plainly; the Ped2 ablations (R8) and seeds (R13) decide whether the attention components do anything.
3. The skip path is necessary, and without it the Transformers are the copy-last-frame baseline. 15-epoch Ped2 ablation: with skip, val skill is +0.273 (ViT) and +0.279 (dual); without skip it is +0.000 and -0.000. The two no-skip models are different architectures (6.7M vs 11.2M parameters) yet give identical metrics to four decimals (causal AUC 0.867 / 0.889, published-style 0.885, 7 false alarms, same delays), which means both output exactly the last frame. Their AUC of 0.867 is therefore the copy-last-frame score (INFERENCE: confirm against the `copy_last_ped2_to_ped2` eval folder). Cause (hypothesis): the 16x16 token decoder cannot reproduce the fine frame change (`diagnose_floor.py`, skill -0.004). Consequence to disclose: a convolutional skip path is not in the proposal, and it is what makes the model learn at all.
4. On Ped2 the causal micro AUC does not separate trained models from the copy baseline at 15 epochs: dual+skip 0.867 and ViT+skip 0.859 against the no-skip (copy) 0.867. The trained models do win on macro AUC (0.941 / 0.929 vs 0.889), published-style AUC (0.923 / 0.914 vs 0.885) and false alarms (1 and 2 vs 7 on 32 s), and reach 0.884 to 0.906 with 40 epochs. Report the copy baseline row next to every table and do not rely on micro AUC alone. The no-skip run's shorter delay (28.8 vs 37.8 to 44.6 frames) comes with 783 false alarms/hour, so it is not a real advantage.
5. Spatial-only vs dual at 15 epochs with skip on Ped2: dual 0.867 / 0.941, delay 37.8 / 28, 1 false alarm; ViT 0.859 / 0.929, delay 44.6 / 35, 2 false alarms. A small edge to the dual model on Ped2 (one seed, under 0.015 AUC), whereas on ShanghaiTech the two tie.
6. Protocol B does not favour the proposed architecture. Causal micro AUC to Avenue: U-Net 0.882, ViT 0.872, dual 0.869; to Ped2: U-Net 0.803, dual 0.773, ViT 0.763. Detections to Avenue are 26, 27 and 25 of 74. All three detect 0 of 12 Ped2 segments. False alarms on Avenue rise with model size (15.7, 39.2, 47.1 per hour). So the hypothesis that dual-branch attention with memory transfers better than a plain predictor is not supported by these single-seed runs; report it as a negative result, with the caveats in findings 2 and 8.
7. Zero-shot ShanghaiTech to Avenue loses no AUC versus training on Avenue and has far fewer false alarms, but detects fewer segments (stricter threshold from about 33 normal videos).
8. Zero-shot ShanghaiTech to Ped2 fails on detection. Anomaly definitions differ (cycling is anomalous in Ped2), so domain shift is mixed with label mismatch. Discuss per case.
9. The ShanghaiTech source model is weak whatever the architecture AND whatever the training length. Causal AUC is 0.66 to 0.68 and 17 to 21% of segments are detected for the U-Net (10 and 20 epochs), ViT and dual. Doubling the U-Net's training lifted validation skill from +0.069 to +0.108 (curve below) but left causal AUC (0.658 vs 0.662), detections (34 vs 34) and published-style AUC (0.716 vs 0.715) unchanged, and added false alarms (7 vs 5). Validation skill (error on held-out NORMAL video) therefore does not predict anomaly detection here. Observation worth testing, not yet verified: causal micro AUC (0.66) is far below macro AUC (0.79) and the per-video-normalized AUC (0.72), which is what you would expect if ShanghaiTech's 13 scenes have different normal error scales and one global normalizer misranks frames across videos. A causal scene-adaptive normalizer (running statistics from past frames of the same video) is a CPU-only experiment on saved scores and fits the proposal's online protocol, but it departs from the proposal's source-dataset normalization and must be disclosed.
   Val skill by epoch (U-Net, 10 ep run): -0.220, -0.138, -0.061, -0.029, -0.045, +0.028, +0.021, +0.062, +0.066, +0.069. 20 ep run: about +0.092 at epoch 14, +0.108 at epoch 20 (final).
10. Avenue Protocol A false alarms are very high (243 to 259/hour for U-Net and dual) while Protocol B on Avenue gives 15.7 to 39.2/hour. Likely cause (code-supported, not yet confirmed from the printed log line): Avenue's alarm threshold is fitted on only 2 held-out normal videos, against about 33 for ShanghaiTech.
11. Pixel AUC is dominated by background (0.93 to 0.98 everywhere). Do not use it as evidence of localization quality.

---

## 4. Definitions that fix our numbers (state these in the report)

- Causal scoring: the score for frame t uses only frames before t. Clips are padded by repeating frame 0 at the start.
- Alarm: score above a threshold from held-out normal videos of the source dataset, optionally sustained for a few frames (counted in the delay).
- Delay: frames from annotated onset to first alarm inside the segment. Alarms before onset count as false alarms. Segments with no alarm are missed. Segments starting inside the first 8 frames have undefined delay and are excluded from delay stats.
- Segments: each continuous run of anomalous labelled frames. Our converter gives 74 (Avenue) and 194 (ShanghaiTech), higher than the datasets' official event counts (about 47 and 130). State this.
- ShanghaiTech training uses every 16th target frame (`data.target_stride=16`), 10 epochs, about 971 steps per epoch.
- Published-style AUC uses per-video normalisation, so it is not causal. It is reported only for comparison with papers.
- Frame rates: Ped2 10 fps and ShanghaiTech test 24 fps are assumptions.

## 5. Known gotchas

- Protocol B needs the SOURCE dataset unpacked as well as the target (the threshold comes from source held-out normal videos).
- A run that dies before finishing epoch 1 leaves no checkpoint. Rerun with the same `run_name` to resume once one exists.
- ShanghaiTech training once crashed with "DataLoader worker killed" in epoch 1. The fix (12-frame cache per video) is in the repo. Cause assumed to be RAM, never confirmed (training finished after the fix, which fits RAM but does not prove it). If it recurs, use `data.num_workers=1` and run `cat /sys/fs/cgroup/memory.events; free -h`.
- Optical flow cache is on local disk and must be rebuilt every session (`python -m vad.data.flow <dataset>`). ShanghaiTech flow is about 40 to 60 min (estimate).
- Protocol B takes the source from the checkpoint's own config, so `--source` is not needed; `--dataset` is the target. A source with no unpacked data fails with `no held-out normal videos for source '<name>'` (the first Protocol B attempt hit this).
- Protocol B for a flow-based model (`dual_branch`) needs the SOURCE dataset's train flow as well as the target's flow (the threshold is fitted on source held-out normal videos). Missing it gives `FileNotFoundError: /content/data/flow/<source>/train/<video>.npy`. `vad.data.flow` has only `--split` and `--size` options: no way to limit it to some videos, and `--size` must stay at the training default.
- Pasted Colab progress bars are thousands of lines. Use `2>&1 | tail -12` on evaluate commands.
- Colab disconnects: rerun the same train command with the same `run_name` to resume. Evaluations save to Drive as they finish.

## 6. Experiment log (append one row per run, newest at the bottom)

| Date | Who | run_name | What / config change | Frame AUC | Delay | False alarms | Notes |
|---|---|---|---|---|---|---|---|
| Nov 2026 | | ped2_unet_baseline | U-Net, 40 epochs, constant LR, lr 1e-4 | 0.870 | mean about 42 (before the delay fix) | 8 / 32 s | Under-trained, do not use in final tables |
| Nov 2026 | | sanity_lr_scan | sanity_overfit, 32 clips, 600 steps, AMP | n/a | n/a | n/a | Copy loss 0.00849. U-Net lr 1e-4 skill -0.03, 1e-3 +0.21. spatial_vit / dual_branch (no skip): skill about 0 at every lr up to 3e-3 |
| Nov 2026 | | diagnose_floor | perfect change predicted only at 16x16 resolution | n/a | n/a | n/a | Skill -0.004: token-only decoder cannot beat copy-last-frame (gradient loss is 97% of the loss) |
| Nov 2026 | | sanity_skip_scan | model.skip=true, lr 1e-3, 32 clips | n/a | n/a | n/a | spatial_vit +0.354, dual_branch +0.418 (overfit test only) |
| Nov 2026 | | ped2_unet_lr1e3_sa | U-Net, lr 1e-3, cosine, 40 ep (best ckpt epoch 28) | 0.906 (macro 0.970) | mean 33.6, median 19 | 1 / 32 s | 1.9M params, 204 FPS. Fair baseline for all later tables |
| Nov 2026 | | ped2_vit_skip_sa | spatial_vit, skip, head_init small, lr 1e-3, cosine | 0.884 (macro 0.945) | mean 39.6, median 36 | 1 / 32 s | 7.2M params, 140 FPS |
| Nov 2026 | | ped2_dual_skip_sa | dual_branch, skip, flow, head_init small, lr 1e-3, cosine | 0.886 (macro 0.956) | mean 38.8, median 26 | 1 / 32 s | 11.7M params, 53 FPS |
| Nov 2026 | | ped2_dual_skip_mem_e15_sa | dual_branch, skip, memory (256 slots), cosine, 15 ep, lambdas 0.1 / 0.0002 / 0.1 | 0.867 (macro 0.940) | mean 37.8, median 28 | 1 / 32 s | 12.1M params. Val skill +0.281 |
| Nov 2026 | | (data) avenue, shanghaitech | converted, packed, verified | n/a | n/a | n/a | Statistics in PROJECT_GUIDE C2 |
| Nov 2026 | | ped2_dual_skip_e15_sa | dual_branch, skip, no memory, lr 1e-3, cosine, 15 ep (memory control) | 0.867 (macro 0.941) | mean 37.8, median 28 | 1 / 32 s | Val skill +0.279. Identical to memory run |
| Nov 2026 | | avenue_unet_e6_sa | Avenue U-Net, lr 1e-3, cosine, 6 ep | 0.861 (macro 0.858; pub 0.843) | mean 11.8 / median 3, 43/74 | 31 / 459 s | Pixel AUC 0.938 |
| Nov 2026 | | sht_unet_s16_e10_sa | SHT U-Net, lr 1e-3, cosine, 10 ep, stride 16 | 0.662 (macro 0.795; pub 0.715) | mean 42.3 / median 13.5, 34/194 | 5 / 945 s | Val skill +0.069. Needed frame-cache fix |
| Nov 2026 | | sht_vit_skip_s16_e10_sa | SHT ViT, skip, same recipe | 0.678 (macro 0.792; pub 0.708) | mean 46.3 / median 14.5, 38/194 | 8 / 945 s | Val skill +0.139. Evaluated 30 Nov (the first attempt was cut off by the Colab session ending) |
| Nov 2026 | | sht_unet to ped2 | Protocol B | 0.803 (macro 0.878; pub 0.837) | 0/12 | 0 / 32 s | |
| Nov 2026 | | sht_unet to avenue | Protocol B | 0.882 (macro 0.877; pub 0.840) | mean 29.6 / median 7.5, 26/74 | 2 / 459 s | |
| Nov 2026 | | sht_vit to ped2 | Protocol B | 0.763 (macro 0.850; pub 0.800) | 0/12 | 0 / 32 s | |
| Nov 2026 | | sht_vit to avenue | Protocol B | 0.872 (macro 0.868; pub 0.828) | mean 29.1 / median 7.0, 27/74 | 5 / 459 s | |
| Nov 2026 | | analysis: sht_unet to ped2 | error_analysis + sweep | n/a | oracle 5/12 at 1 FA, median 67.5 | n/a | Analysis only |
| Dec 2026 | | avenue_dual_skip_e6_sa | Avenue dual, skip, flow, lr 1e-3, cosine, 6 ep | 0.867 (macro 0.875; pub 0.836) | mean 12.5 / median 4.5, 49/74 | 33 / 459 s | Val skill +0.086. Tie with U-Net |
| Dec 2026 | | sht_dual_skip_s16_e10_sa | SHT dual, skip, flow, lr 1e-3, cosine, 10 ep, stride 16 | 0.679 (macro 0.792; pub 0.710) | mean 45.4 / median 15.0, 40/194 | 9 / 945 s | Val skill +0.137. Tie with ViT |
| Dec 2026 | | sht_dual to ped2 / avenue | Protocol B attempt | n/a | n/a | n/a | Failed: ShanghaiTech train flow missing (see gotchas). Flow then built (330 videos, 35 min) and the evaluations rerun, see next rows |
| Dec 2026 | | sht_dual to ped2 | Protocol B | 0.773 (macro 0.852; pub 0.803) | 0/12 | 0 / 32 s | |
| Dec 2026 | | sht_dual to avenue | Protocol B | 0.869 (macro 0.865; pub 0.830) | mean 29.9 / median 8.0, 25/74 | 6 / 459 s | |
| Dec 2026 | | ped2_dual_noskip_e15_sa | Ablation: dual, no skip, 15 ep | 0.867 (macro 0.889; pub 0.885) | mean 28.8 / median 20.0 | 7 / 32 s | Val skill +0.000. Equals copy-last-frame |
| Dec 2026 | | ped2_vit_skip_e15_sa | Ablation: ViT, skip, 15 ep | 0.859 (macro 0.929; pub 0.914) | mean 44.6 / median 35.0 | 2 / 32 s | Val skill +0.273 |
| Dec 2026 | | ped2_vit_noskip_e15_sa | Ablation: ViT, no skip, 15 ep | 0.867 (macro 0.889; pub 0.885) | mean 28.8 / median 20.0 | 7 / 32 s | Val skill -0.000. Identical to dual no-skip |
| Dec 2026 | | sht_unet_s16_e20_sa | SHT U-Net, lr 1e-3, cosine, 20 ep, stride 16 | 0.658 (macro 0.794; pub 0.716) | mean 49.6 / median 15.5, 34/194 | 7 / 945 s | Val skill +0.108. No gain over 10 ep. About 2.5 h incl. one resume |
| | | | | | | | |

## 7. What is on Drive (`My Drive/vad_project/`)

| Folder / file | Contents | Keep? |
|---|---|---|
| `archives/` | `ped2_processed.tar`, `avenue_processed.tar`, `shanghaitech_processed.tar` (about 8 GB) | Yes. Needed every session (`prepare unpack`) |
| `raw/` | Original downloads and zips | Optional once archives exist. Keep the download links in the README |
| `checkpoints/<run_name>/` | `last.ckpt` and best checkpoint, e.g. `epoch=9-step=9710.ckpt` | Yes. Never commit to git. Current runs: ped2_dummy, ped2_dual, ped2_dual_skip_*, ped2_dual_noskip_e15_sa, ped2_unet_*, ped2_vit_*, ped2_vit_skip_e15_sa, ped2_vit_noskip_e15_sa, avenue_unet_e6_sa, avenue_dual_skip_e6_sa, sht_unet_s16_e10_sa, sht_unet_s16_e20_sa, sht_vit_skip_s16_e10_sa, sht_dual_skip_s16_e10_sa |
| `results/eval/<run>_<source>_to_<target>/` | `scores.npz`, `normalizer.json`, error CSVs, sweep outputs, plots | Yes. These are the source of truth for every table above |
| `results/preview_*.png` | Dataset sanity previews | Yes |
| `logs/` | Lightning / TensorBoard logs | Optional |
| `EXPERIMENT_LOG.md` (this file) | Copy for safekeeping | Optional. The git copy is the master |

Add a `checkpoints/README.txt` that maps each checkpoint to its git commit hash and exact train command, since the config and code must match to reload it.
