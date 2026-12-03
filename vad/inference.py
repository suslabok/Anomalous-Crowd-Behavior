"""Causal inference on an arbitrary video: shared by the web app and any script (no web framework imported here).

The operating point (normalizer, threshold, smoothing, persistence) is NEVER fitted on the uploaded video. It is
read from the ``normalizer.json`` / ``metrics.json`` that scripts/evaluate.py wrote for the exact checkpoint, so the
demo uses the same rule that produced the reported numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from vad.data.common import clip_frame_indices
from vad.data.flow import farneback, small_gray
from vad.eval.metrics import blur_maps
from vad.eval.scoring import Normalizer, alarm_signal, causal_smooth, patch_pool, topk_mean
from vad.models import build_model


@dataclass
class Deployment:
    model: torch.nn.Module
    cfg: object
    normalizer: Normalizer
    metrics: dict
    device: torch.device
    label: str
    checkpoint: Path
    eval_dir: Path

    @property
    def threshold(self) -> float:
        return float(self.metrics["threshold"])

    @property
    def eval_cfg(self) -> dict:
        return self.metrics["eval_cfg"]

    @property
    def clip_len(self) -> int:
        return int(self.cfg.data.clip_len)


@dataclass
class Analysis:
    """Everything the UI needs, kept compact (frames at model resolution, error maps in float16)."""
    fps: float
    raw: np.ndarray            # [T] top-k patch error before normalisation
    score: np.ndarray          # [T] causal normalised, smoothed score
    alarm: np.ndarray          # [T] bool, False during warm-up
    armed: np.ndarray          # [T] bool, False while the clip history is replicate-padded
    orig: np.ndarray           # [T,H,W,3] uint8 RGB
    pred: np.ndarray           # [T,H,W,3] uint8 RGB
    err: np.ndarray            # [T,H,W] float16 smoothed squared error
    source_size: tuple         # (w, h) of the uploaded video


def predictor_state_dict(checkpoint_state: dict):
    """Strip the ``model.`` prefix of Lightning checkpoints so the bare predictor can be loaded strictly."""
    state = checkpoint_state["state_dict"]
    keys = list(state)
    if keys and all(k.startswith("model.") for k in keys):
        return {k[len("model."):]: v for k, v in state.items()}
    if any(k.startswith("model.") for k in keys):
        raise ValueError("Checkpoint has a mixed Lightning/raw state_dict; it cannot be loaded safely.")
    return state


def validate_artifacts(checkpoint, eval_dir) -> list[str]:
    errors = []
    if not checkpoint or not Path(checkpoint).is_file():
        errors.append("The checkpoint (.ckpt) was not found.")
    if not eval_dir or not Path(eval_dir).is_dir():
        errors.append("The matching evaluation folder was not found.")
    elif not (Path(eval_dir) / "normalizer.json").is_file() or not (Path(eval_dir) / "metrics.json").is_file():
        errors.append("The evaluation folder must contain normalizer.json and metrics.json written by scripts/evaluate.py.")
    return errors


def load_deployment(checkpoint, eval_dir, label: str | None = None, device: str | None = None) -> Deployment:
    errs = validate_artifacts(checkpoint, eval_dir)
    if errs:
        raise FileNotFoundError(" ".join(errs))
    # The checkpoint is a trusted artifact of this project (Lightning pickles the config), hence weights_only=False.
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(ck["hyper_parameters"]["cfg"])
    model = build_model(cfg)
    model.load_state_dict(predictor_state_dict(ck))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    result = Path(eval_dir)
    metrics = json.loads((result / "metrics.json").read_text())
    return Deployment(model, cfg, Normalizer.load(result / "normalizer.json"), metrics, dev,
                      label or Path(checkpoint).parent.name, Path(checkpoint), result)


def decode_video(path, max_frames: int, max_side: int = 960):
    """Read up to ``max_frames`` frames as BGR. Returns (frames, fps, (orig_w, orig_h), total_frames_in_file)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not read this video. Try an MP4 (H.264) or AVI file.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if max(f.shape[:2]) > max_side:           # bound memory for large uploads; the model resizes to 224 anyway
            s = max_side / max(f.shape[:2])
            f = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        frames.append(f)
    cap.release()
    if len(frames) < 2:
        raise ValueError("The video needs at least two readable frames.")
    return frames, (fps if fps > 0 else 25.0), (w0, h0), total


def model_frame(bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR frame -> RGB float32 [3,H,W] in [0,1] at the model resolution."""
    if bgr.shape[:2] != (size, size):
        bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255.0


def clip_flow(frames, indices, size: int) -> np.ndarray:
    out = np.zeros((len(indices) - 1, 2, size, size), np.float32)
    for k, (a, b) in enumerate(zip(indices[:-1], indices[1:])):
        if b == a + 1:                              # replicate-padded frames keep zero flow
            out[k] = farneback(small_gray(frames[a], size), small_gray(frames[b], size))
    return out


@torch.no_grad()
def analyze(frames, fps: float, dep: Deployment, source_size=None, batch: int = 8,
            progress: Callable[[int, int], None] | None = None) -> Analysis:
    """Frame t is predicted from frames before t only, so the score of frame t never depends on the future."""
    cfg, ec, dev = dep.cfg, dep.eval_cfg, dep.device
    dc = cfg.data
    n = len(frames)
    use_flow = cfg.model.name == "dual_branch" and cfg.model.temporal_input in ("flow", "both")
    mf = [model_frame(f, dc.img_size) for f in frames]            # all frames at model size (n*3*224*224*4 bytes)
    raw = np.zeros(n)
    pred_u8 = np.zeros((n, dc.img_size, dc.img_size, 3), np.uint8)
    err = np.zeros((n, dc.img_size, dc.img_size), np.float16)
    for s in range(0, n, batch):
        ts = list(range(s, min(s + batch, n)))
        clips, flows = [], []
        for t in ts:
            idx = clip_frame_indices(t, dc.clip_len, n)
            clips.append(np.stack([mf[i] for i in idx]))
            if use_flow:
                flows.append(clip_flow(frames, idx, dc.flow_size))
        clip = torch.from_numpy(np.stack(clips)).to(dev)
        flow = torch.from_numpy(np.stack(flows)).to(dev) if use_flow else None
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            pred = dep.model(clip, flow)
        pred = pred.float().clamp(0, 1)
        target = torch.from_numpy(np.stack([mf[t] for t in ts])).to(dev)
        e = (pred - target).pow(2).mean(1).cpu().numpy()          # [b,H,W]
        pred_np = pred.cpu().numpy()
        for j, t in enumerate(ts):
            raw[t] = float(topk_mean(patch_pool(e[j][None], ec["patch"]), ec["topk"])[0])
            pred_u8[t] = (pred_np[j].transpose(1, 2, 0) * 255).round().astype(np.uint8)
            err[t] = e[j]
        if progress:
            progress(ts[-1] + 1, n)
    score = causal_smooth(dep.normalizer(raw), int(ec["smooth"]))
    alarm = alarm_signal(score, dep.threshold, int(ec["min_consecutive"]))
    armed = np.arange(n) >= dc.clip_len
    alarm[~armed] = False
    orig = np.stack([cv2.cvtColor(cv2.resize(f, (dc.img_size, dc.img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                     for f in frames])
    err = blur_maps(err.astype(np.float32), float(ec.get("map_sigma", 4.0))).astype(np.float16)
    return Analysis(fps, raw, score, alarm, armed, orig, pred_u8, err, source_size or (frames[0].shape[1], frames[0].shape[0]))


# ------------------------------------------------------------------ presentation helpers
def alarm_segments(alarm: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of alarm frames as inclusive (start, end) pairs."""
    segs, start = [], None
    for t, a in enumerate(alarm):
        if a and start is None:
            start = t
        if not a and start is not None:
            segs.append((start, t - 1)); start = None
    if start is not None:
        segs.append((start, len(alarm) - 1))
    return segs


def heat_scale(err: np.ndarray, armed: np.ndarray) -> float:
    """One colour scale for the whole video, so heat colours are comparable between frames."""
    sel = err[armed] if armed.any() else err
    return max(float(np.percentile(sel.astype(np.float32), 99.5)), 1e-8)


def anomaly_box(err_map: np.ndarray, scale: float, rel: float = 0.5):
    """Bounding box (x0,y0,x1,y1 in map pixels) of the connected region around the error peak: pixels above ``rel`` of the
    peak. A heuristic localisation aid, not a validated detector (the proposal's 'mask or bounding box', section 3.4)."""
    m = err_map.astype(np.float32)
    peak = float(m.max())
    if peak < 0.15 * scale:                       # nothing stands out against the video-wide scale
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats((m >= rel * peak).astype(np.uint8), 8)
    py, px = np.unravel_index(int(m.argmax()), m.shape)
    k = int(lab[py, px])
    if k == 0:
        return None
    x, y, w, h = stats[k, :4]
    return int(x), int(y), int(x + w), int(y + h)


def render(analysis: Analysis, i: int, kind: str, scale: float, size: int = 448, quality: int = 85) -> bytes:
    """JPEG bytes of frame ``i``: orig | pred | heat | overlay (overlay adds the box while the alarm is on)."""
    if kind == "orig":
        img = cv2.cvtColor(analysis.orig[i], cv2.COLOR_RGB2BGR)
    elif kind == "pred":
        img = cv2.cvtColor(analysis.pred[i], cv2.COLOR_RGB2BGR)
    else:
        norm = np.clip(analysis.err[i].astype(np.float32) / scale, 0, 1)
        heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        if kind == "heat":
            img = heat
        else:                                      # overlay: heat only where the error is noticeable
            base = cv2.cvtColor(analysis.orig[i], cv2.COLOR_RGB2BGR)
            a = (np.clip((norm - 0.15) / 0.85, 0, 1) * 0.75)[..., None]
            img = (base * (1 - a) + heat * a).astype(np.uint8)
            box = anomaly_box(analysis.err[i], scale) if analysis.alarm[i] else None
            if box:
                cv2.rectangle(img, box[:2], box[2:], (80, 200, 255), 2)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC if size > img.shape[0] else cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()
