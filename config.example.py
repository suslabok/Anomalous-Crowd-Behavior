"""Optional local settings for the demo (copy to config.py, which is git-ignored).

Default selection is the ShanghaiTech U-Net, the best cross-scene model in the
saved evaluations. Paths are relative to the repository root. The evaluation
folder MUST come from evaluating that exact checkpoint: it supplies the frozen
normaliser and alarm threshold. Environment variables VAD_DEMO_CHECKPOINT,
VAD_DEMO_EVAL_DIR and VAD_DEMO_LABEL take priority.
"""
FINAL_CHECKPOINT_PATH = "checkpoint/sht_unet_s16_e10_sa/epoch=9-step=9710.ckpt"
FINAL_EVAL_DIR = "evals/sht_unet_s16_e10_sa_shanghaitech_to_shanghaitech"
MODEL_LABEL = "ShanghaiTech U-Net — cross-scene (epoch 9)"
MAX_VIDEO_FRAMES = 300
