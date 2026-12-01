"""Interactive, causal anomaly-detection demo.

Run from the repository root after installing requirements::

    streamlit run app.py

Before presenting results, copy ``config.example.py`` to ``config.py`` and fill in the
checkpoint and the matching evaluation folder.  The app intentionally will not invent a threshold:
it loads the normalizer and threshold frozen by ``scripts/evaluate.py`` for that checkpoint.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from omegaconf import OmegaConf

from vad.data.common import clip_frame_indices
from vad.data.flow import farneback, small_gray
from vad.eval.scoring import Normalizer, alarm_signal, causal_smooth, patch_pool, topk_mean
from vad.models import build_model


def deployment_defaults():
    """Read optional untracked local settings, otherwise leave conspicuous required placeholders."""
    try:
        import config
        checkpoint = config.FINAL_CHECKPOINT_PATH
        eval_dir = config.FINAL_EVAL_DIR
        label = config.MODEL_LABEL
        max_frames = config.MAX_VIDEO_FRAMES
    except ImportError:
        checkpoint, eval_dir = "", ""
        label, max_frames = "Final model pending selection", 300
    return {
        "checkpoint": os.getenv("VAD_DEMO_CHECKPOINT", checkpoint),
        "eval_dir": os.getenv("VAD_DEMO_EVAL_DIR", eval_dir),
        "label": label,
        "max_frames": int(max_frames),
    }


def validate_artifacts(checkpoint: str, eval_dir: str):
    """Return user-actionable errors before loading a potentially large model."""
    errors = []
    ckpt, result = Path(checkpoint), Path(eval_dir)
    if not checkpoint or not ckpt.is_file():
        errors.append("Select the final `.ckpt` file.")
    if not eval_dir or not result.is_dir():
        errors.append("Select the matching evaluation-results folder.")
    elif not (result / "normalizer.json").is_file() or not (result / "metrics.json").is_file():
        errors.append("The evaluation folder must contain `normalizer.json` and `metrics.json` from `evaluate.py`.")
    return errors


def predictor_state_dict(checkpoint_state: dict):
    """Extract raw predictor weights from this project's Lightning checkpoints.

    ``train.py`` saves a VADLitModule, whose model weights are named ``model.<layer>``.  The demo
    instantiates the predictor directly, so it must remove that wrapper prefix before strict loading.
    """
    state = checkpoint_state["state_dict"]
    keys = list(state)
    if keys and all(k.startswith("model.") for k in keys):
        return {k[len("model."):]: value for k, value in state.items()}
    if any(k.startswith("model.") for k in keys):
        raise ValueError("Checkpoint has a mixed Lightning/raw state_dict; it cannot be loaded safely.")
    return state


@st.cache_resource(show_spinner="Loading the selected checkpoint…")
def load_deployment(checkpoint: str, eval_dir: str):
    """Load a trusted project checkpoint and its pre-fitted, fixed operating point."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["hyper_parameters"]["cfg"])
    model = build_model(cfg)
    model.load_state_dict(predictor_state_dict(ck))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    result = Path(eval_dir)
    metrics = json.loads((result / "metrics.json").read_text())
    return model, cfg, Normalizer.load(result / "normalizer.json"), metrics, device


def decode_upload(upload, max_frames: int):
    """Decode an uploaded video into BGR frames, retaining only the configurable demo limit."""
    suffix = Path(upload.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(upload.getvalue())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise ValueError("OpenCV could not read this video. Try MP4/H.264.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = []
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        cap.release()
        if len(frames) < 2:
            raise ValueError("The video needs at least two readable frames.")
        return frames, fps
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def model_frame(bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR OpenCV frame -> RGB model tensor layout [3,H,W], values in [0,1]."""
    if bgr.shape[:2] != (size, size):
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0


def clip_flow(frames, indices, size: int) -> np.ndarray:
    """Online Farneback flow for one causal clip; repeated padded frames retain zero flow."""
    out = np.zeros((len(indices) - 1, 2, size, size), np.float32)
    for k, (a, b) in enumerate(zip(indices[:-1], indices[1:])):
        if b == a + 1:
            out[k] = farneback(small_gray(frames[a], size), small_gray(frames[b], size))
    return out


@torch.no_grad()
def score_video(frames, deployment):
    """Run causal, frame-by-frame inference using the trained model's own saved configuration."""
    model, cfg, normalizer, metrics, device = deployment
    dc, ec = cfg.data, metrics["eval_cfg"]
    use_flow = cfg.model.name == "dual_branch" and cfg.model.temporal_input in ("flow", "both")
    raw_scores, predictions, error_maps = [], [], []
    progress = st.progress(0, text="Scoring uploaded video…")
    for t, target_bgr in enumerate(frames):
        indices = clip_frame_indices(t, dc.clip_len, len(frames))
        clip = torch.from_numpy(np.stack([model_frame(frames[i], dc.img_size) for i in indices])).unsqueeze(0).to(device)
        flow = None
        if use_flow:
            flow = torch.from_numpy(clip_flow(frames, indices, dc.flow_size)).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            pred = model(clip, flow)
        target = torch.from_numpy(model_frame(target_bgr, dc.img_size)).to(device)
        err = (pred[0].float() - target.float()).pow(2).mean(0).cpu().numpy()
        raw_scores.append(float(topk_mean(patch_pool(err[None], ec["patch"]), ec["topk"])[0]))
        predictions.append(pred[0].float().clamp(0, 1).cpu().numpy())
        error_maps.append(err)
        progress.progress((t + 1) / len(frames), text=f"Scored frame {t + 1}/{len(frames)}")
    progress.empty()
    scores = causal_smooth(normalizer(raw_scores), int(ec["smooth"]))
    alarms = alarm_signal(scores, float(metrics["threshold"]), int(ec["min_consecutive"]))
    alarms[:dc.clip_len] = False  # the detector is not armed while its history is replicate-padded
    return np.asarray(raw_scores), scores, alarms, np.stack(predictions), np.stack(error_maps)


def show_help():
    with st.expander("How to configure and run this demo", expanded=False):
        st.markdown("""
1. Select one final checkpoint only after the experiment comparison is complete.
2. Run `scripts/evaluate.py` for that exact checkpoint. Keep its `normalizer.json` and `metrics.json` together.
3. Copy `config.example.py` to `config.py`, then fill in the two required absolute paths; or supply
   `VAD_DEMO_CHECKPOINT` and `VAD_DEMO_EVAL_DIR` environment variables.
4. Install the project requirements and start the app with `streamlit run app.py`.

The demo never fits a threshold to an uploaded video. It applies the source-dataset normalizer, causal smoothing,
threshold and persistence rule saved during evaluation. Early frames are shown as *warming up* because their input
history contains replicate padding. Uploaded footage is for demonstration only; it is not a validated benchmark.
        """)


def main():
    st.set_page_config(page_title="Crowd Anomaly Detection", page_icon="🎥", layout="wide")
    defaults = deployment_defaults()
    st.title("Causal Crowd Anomaly Detection")
    st.caption("Next-frame prediction, causal anomaly scoring, alarm state, and pixel-level prediction-error localization.")
    show_help()

    with st.sidebar:
        st.header("Deployment settings")
        st.caption("Replace placeholders only after selecting the final evaluated model.")
        label = st.text_input("Model label", value=defaults["label"])
        checkpoint = st.text_input("Final checkpoint path *", value=defaults["checkpoint"], placeholder="/absolute/path/to/best.ckpt")
        eval_dir = st.text_input("Matching evaluation folder *", value=defaults["eval_dir"], placeholder="/absolute/path/to/results/eval/final_run")
        max_frames = st.number_input("Maximum uploaded frames", min_value=20, max_value=2000,
                                     value=defaults["max_frames"], step=10)
    errors = validate_artifacts(checkpoint, eval_dir)
    if errors:
        st.warning("Demo configuration is pending:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.info("Set the required checkpoint and evaluation folder in the sidebar or `config.py`, then rerun.")
        return

    try:
        deployment = load_deployment(checkpoint, eval_dir)
    except Exception as exc:
        st.error(f"Could not load the selected deployment artifacts: {exc}")
        return
    _, cfg, _, metrics, device = deployment
    st.success(f"Ready: {label} · {cfg.model.name} · {cfg.data.img_size}px · {device.type.upper()}")
    details, operating_point = st.columns([2, 1])
    with details:
        st.caption("Upload a short video to inspect causal anomaly scores and prediction-error localization.")
    with operating_point:
        st.caption(f"Threshold {metrics['threshold']:.3f} · smooth {metrics['eval_cfg']['smooth']} · "
                   f"persistence {metrics['eval_cfg']['min_consecutive']}")
    st.divider()

    upload = st.file_uploader("Upload a short crowd video", type=["mp4", "avi", "mov", "mkv"])
    if upload is None:
        st.info("Choose a video to begin analysis. Scores use only frames that occur before the frame being evaluated.")
        return
    try:
        frames, fps = decode_upload(upload, int(max_frames))
        raw, scores, alarms, predictions, maps = score_video(frames, deployment)
    except Exception as exc:
        st.error(f"Could not analyse the video: {exc}")
        return

    armed = np.arange(len(frames)) >= cfg.data.clip_len
    st.subheader("Analysis dashboard")
    a, b, c, d = st.columns(4)
    a.metric("Frames analysed", len(frames))
    b.metric("Alarms after warm-up", int(alarms.sum()))
    c.metric("Peak causal score", f"{scores.max():.2f}")
    d.metric("Video FPS", f"{fps:.1f}" if fps else "unknown")
    score_tab, frame_tab = st.tabs(["Score timeline", "Frame inspector"])
    with score_tab:
        st.caption("The orange threshold line is fixed from normal validation footage; it is not fitted to this upload.")
        chart = {"causal score": scores, "threshold": np.full(len(scores), metrics["threshold"], np.float32)}
        st.line_chart(chart)
        if alarms.any():
            st.success(f"Alarm raised at frame {int(np.flatnonzero(alarms)[0])}; {int(alarms.sum())} frame(s) are above the fixed rule.")
        else:
            st.info("No alarm was raised under the fixed operating point.")
    with frame_tab:
        st.caption("Compare the uploaded frame, its next-frame prediction, and the corresponding pixel-level error.")
        frame_i = st.slider("Inspect frame", min_value=0, max_value=len(frames) - 1,
                            value=min(len(frames) - 1, cfg.data.clip_len))
        status = "WARMING UP" if not armed[frame_i] else ("ALARM" if alarms[frame_i] else "monitoring")
        st.subheader(f"Frame {frame_i}: {status} · score {scores[frame_i]:.2f}")
        target_rgb = cv2.cvtColor(cv2.resize(frames[frame_i], (cfg.data.img_size, cfg.data.img_size)), cv2.COLOR_BGR2RGB)
        pred_rgb = (predictions[frame_i].transpose(1, 2, 0) * 255).astype(np.uint8)
        vmax = max(float(np.percentile(maps, 99)), 1e-8)
        one, two, three = st.columns(3)
        one.image(target_rgb, caption="Uploaded frame", use_container_width=True)
        two.image(pred_rgb, caption="Predicted next frame", use_container_width=True)
        three.image(np.clip(maps[frame_i] / vmax, 0, 1), caption="Prediction-error heatmap", clamp=True,
                    use_container_width=True)
        st.caption("Heatmaps show squared RGB prediction error. They are not ground-truth masks or safety alerts.")


if __name__ == "__main__":
    main()
