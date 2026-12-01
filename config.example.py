"""Local deployment settings for app.py.

Copy this file to ``config.py`` (which is git-ignored) after choosing the final model.
The evaluation directory MUST come from evaluating that exact checkpoint: it supplies the frozen
normalizer and alarm threshold, so the demo does not silently recalibrate itself on uploaded video.
"""

# REQUIRED: absolute path to the selected best ``.ckpt`` file.
FINAL_CHECKPOINT_PATH = ""

# REQUIRED: absolute path to the matching ``results/eval/<run>`` folder. It must contain
# ``normalizer.json`` and ``metrics.json`` written by scripts/evaluate.py.
FINAL_EVAL_DIR = ""

# Display-only text; replace when the final model is selected.
MODEL_LABEL = "Final model pending selection"

# Keep demos responsive. This truncates a long upload; it does not change model scoring.
MAX_VIDEO_FRAMES = 300
