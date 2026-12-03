"""Optional local settings for the demo (copy to config.py, which is git-ignored).

Without this file the app uses the first checkpoint in checkpoint/ and the first folder in evals/ that contains a
metrics.json. The evaluation folder MUST come from evaluating that exact checkpoint: it supplies the frozen normaliser
and alarm threshold, so the demo never recalibrates itself on uploaded video. Paths that do not exist are ignored.
Environment variables VAD_DEMO_CHECKPOINT, VAD_DEMO_EVAL_DIR and VAD_DEMO_LABEL take priority.
"""
FINAL_CHECKPOINT_PATH = ""
FINAL_EVAL_DIR = ""
MODEL_LABEL = "Final model pending selection"
