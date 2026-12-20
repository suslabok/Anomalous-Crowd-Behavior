"""Interactive, causal anomaly-detection demo (Streamlit).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from vad_core import StreamingDetector, alarm_sequence, heatmap_from_patches, render_overlay

ROOT = Path(__file__).resolve().parent
KAGGLE_RESULTS = ROOT / "kaggle_outputs" / "results.json"

CSS = """
<style>
:root{
  --accent:#2563eb;
  --accent-soft:rgba(37,99,235,.10);
  --alarm:#dc2626;
  --alarm-soft:rgba(220,38,38,.12);
  --ok:#059669;
  --ok-soft:rgba(5,150,105,.10);
  --muted:rgba(120,120,130,.22);
  --muted-strong:rgba(120,120,130,.35);
  --surface:rgba(120,120,130,.06);
  --surface-raised:rgba(120,120,130,.09);
  --radius:14px;
  --radius-sm:10px;
  --space-xs:8px;
  --space-sm:12px;
  --space-md:20px;
  --space-lg:32px;
  --space-xl:48px;
}

/* ---------- global layout: wider container, generous rhythm */
.block-container{padding-top:2.25rem;padding-bottom:4rem;max-width:1240px}
h1,h2,h3,h4{letter-spacing:-0.015em;font-weight:600}
h1{font-size:2rem;margin:0 0 .35rem 0;line-height:1.15}
h2{font-size:1.25rem;margin:0 0 .5rem 0}
h3{font-size:1.05rem;margin:1.75rem 0 .5rem 0;font-weight:600}
h4{font-size:.95rem;margin:1.5rem 0 .5rem 0;font-weight:600;opacity:.95}

/* ---------- page header block */
.page-head{margin:0 0 1.75rem 0}
.app-sub{
  opacity:.68;font-size:.95rem;max-width:720px;line-height:1.55;
  margin:0 0 1.25rem 0;font-weight:400;
}

/* ---------- status strip: slim, aligned, scannable */
.status-bar{
  display:flex;align-items:center;gap:var(--space-sm);flex-wrap:wrap;
  padding:10px 16px;margin:0;
  border:1px solid var(--muted);border-radius:var(--radius);
  background:var(--surface);font-size:.82rem;line-height:1;
}
.status-bar .dot{
  width:7px;height:7px;border-radius:50%;background:var(--ok);
  display:inline-block;margin-right:8px;vertical-align:middle;
  box-shadow:0 0 0 3px rgba(5,150,105,.18);
}
.status-bar b{font-weight:600;opacity:.95}
.status-bar .sep{opacity:.25;margin:0 2px}
.status-bar .lab{opacity:.6;margin-right:4px;font-size:.78rem;text-transform:uppercase;letter-spacing:.06em}

/* ---------- KPI cards: tighter typography, right-aligned numbers */
.kpi{
  display:flex;flex-direction:column;justify-content:space-between;
  border:1px solid var(--muted);border-radius:var(--radius);
  padding:18px 20px;background:var(--surface);height:100%;
  min-height:110px;transition:border-color .15s ease, background .15s ease;
}
.kpi:hover{border-color:var(--muted-strong);background:var(--surface-raised)}
.kpi small{
  opacity:.55;display:block;font-size:.7rem;font-weight:600;
  text-transform:uppercase;letter-spacing:.08em;margin-bottom:10px;
}
.kpi b{
  font-size:1.65rem;display:block;line-height:1.15;font-weight:600;
  font-variant-numeric:tabular-nums;letter-spacing:-0.01em;
}
.kpi span{
  font-size:.78rem;opacity:.6;display:block;margin-top:6px;line-height:1.35;
}
.kpi.alarm{border-color:var(--alarm);background:var(--alarm-soft)}
.kpi.alarm b{color:var(--alarm)}
.kpi.clear{border-color:var(--ok);background:var(--ok-soft)}
.kpi.clear b{color:var(--ok)}

/* ---------- hero verdict (prominent single card above KPIs) */
.hero{
  display:flex;align-items:center;justify-content:space-between;
  gap:20px;padding:22px 26px;margin:0 0 1.25rem 0;
  border:1px solid var(--muted);border-radius:var(--radius);
  background:var(--surface);
}
.hero.alarm{border-color:var(--alarm);background:var(--alarm-soft)}
.hero.clear{border-color:var(--ok);background:var(--ok-soft)}
.hero-main{display:flex;align-items:center;gap:18px;min-width:0}
.hero-icon{
  width:44px;height:44px;border-radius:12px;flex:0 0 44px;
  display:flex;align-items:center;justify-content:center;
  font-size:1.4rem;font-weight:700;letter-spacing:-.02em;
  background:var(--muted);
}
.hero.alarm .hero-icon{background:var(--alarm);color:#fff}
.hero.clear .hero-icon{background:var(--ok);color:#fff}
.hero-txt{display:flex;flex-direction:column;gap:3px;min-width:0}
.hero-txt b{font-size:1.1rem;font-weight:600;letter-spacing:-.01em}
.hero-txt span{font-size:.85rem;opacity:.7}
.hero-meta{
  display:flex;gap:18px;flex-wrap:wrap;justify-content:flex-end;
  font-size:.82rem;
}
.hero-meta div{display:flex;flex-direction:column;gap:2px;align-items:flex-end}
.hero-meta div small{opacity:.55;text-transform:uppercase;letter-spacing:.06em;font-size:.68rem}
.hero-meta div b{font-weight:600;font-variant-numeric:tabular-nums}

/* ---------- pills */
.pill{
  display:inline-block;padding:4px 12px;border-radius:999px;
  font-weight:600;font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;
  background:var(--muted);color:inherit;
}
.pill.alarm{background:var(--alarm);color:#fff}
.pill.ok{background:var(--ok-soft);color:var(--ok)}
.pill.warm{background:rgba(234,179,8,.15);color:#a16207}

/* ---------- inspector header: pill + meta line */
.insp-head{display:flex;align-items:center;gap:14px;margin:4px 0 14px 0;flex-wrap:wrap}
.insp-meta{font-size:.85rem;opacity:.8;font-variant-numeric:tabular-nums}
.insp-meta b{font-weight:600;opacity:.95;margin:0 2px}
.insp-meta .sep{opacity:.3;margin:0 6px}

/* ---------- event chip row */
.chip-row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 14px 0}

/* ---------- empty state for upload */
.empty-upload{
  border:1.5px dashed var(--muted-strong);border-radius:var(--radius);
  padding:40px 24px;text-align:center;margin:1rem 0 1.5rem 0;
  background:var(--surface);
}
.empty-upload .ico{font-size:2rem;opacity:.5;margin-bottom:8px;display:block}
.empty-upload b{font-weight:600;font-size:1rem;display:block;margin-bottom:4px}
.empty-upload span{opacity:.65;font-size:.88rem;display:block;max-width:420px;margin:0 auto;line-height:1.5}

/* ---------- notes */
.note{
  border-left:3px solid var(--accent);padding:8px 0 8px 14px;margin:10px 0;
  font-size:.86rem;line-height:1.55;opacity:.88;
}
.note.neg{border-color:var(--alarm)}
.note b{font-weight:600}

/* ---------- section captions */
.section-lead{
  opacity:.65;font-size:.88rem;margin:-.4rem 0 1.25rem 0;
  line-height:1.55;max-width:780px;
}
.caption-sm{opacity:.55;font-size:.78rem;line-height:1.5;margin-top:.5rem}

/* ---------- sidebar styling */
section[data-testid="stSidebar"]{padding-top:1rem}
section[data-testid="stSidebar"] h2{
  font-size:.72rem;text-transform:uppercase;letter-spacing:.1em;
  opacity:.55;font-weight:700;margin:1.75rem 0 .75rem 0;
}
section[data-testid="stSidebar"] h2:first-of-type{margin-top:.25rem}
section[data-testid="stSidebar"] hr{margin:1.5rem 0 .25rem 0;opacity:.12}
section[data-testid="stSidebar"] .stCaption{
  font-size:.78rem;line-height:1.5;opacity:.65;margin-bottom:.75rem
}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]{min-height:60px}
section[data-testid="stSidebar"] label p{font-size:.82rem;font-weight:500;opacity:.85}

/* ---------- tab bar */
button[data-baseweb="tab"]{
  font-weight:500;font-size:.92rem;padding:.75rem .25rem;letter-spacing:-.005em
}
div[data-baseweb="tab-list"]{gap:2.25rem;border-bottom:1px solid var(--muted);margin-bottom:1.5rem}
div[data-baseweb="tab-highlight"]{height:2px}

/* ---------- buttons */
.stButton button{
  border-radius:var(--radius-sm);font-weight:500;font-size:.88rem;
  padding:.4rem .85rem;transition:all .15s ease;
}
.stButton button[kind="primary"]{font-weight:600}

/* ---------- download button & alerts */
.stAlert{border-radius:var(--radius)}
.stDownloadButton button{
  border-radius:var(--radius-sm);font-weight:500;font-size:.85rem;
}

/* ---------- Streamlit metric tweaks */
[data-testid="stMetric"]{
  background:var(--surface);border:1px solid var(--muted);
  border-radius:var(--radius);padding:14px 16px;
}
[data-testid="stMetricLabel"]{opacity:.55;font-size:.72rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em}
[data-testid="stMetricValue"]{font-size:1.4rem;font-weight:600;letter-spacing:-.01em;font-variant-numeric:tabular-nums}

/* ---------- dataframe */
[data-testid="stDataFrame"]{border-radius:var(--radius);overflow:hidden}

/* ---------- misc */
hr{border:none;border-top:1px solid var(--muted);margin:2rem 0}
footer{visibility:hidden}
#MainMenu{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
</style>
"""

KINDS = [
    ("orig",    "Original"),
    ("heat",    "Anomaly heatmap"),
    ("overlay", "Overlay + alarm"),
]


# ------------------------------------------------------------------ configuration
def model_path_default() -> str:
    try:
        import config
        p = Path(getattr(config, "VAD_MODEL_PATH", ""))
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            return str(p)
    except (ImportError, AttributeError):
        pass
    env = os.getenv("VAD_MODEL_PATH", "")
    if env and Path(env).is_file():
        return env
    return str(ROOT / "checkpoint" / "vad_model.pt")


# ------------------------------------------------------------------ model loading
@st.cache_resource(show_spinner="Loading model… (DINOv2 weights download on first run)")
def load_detector(model_path: str) -> StreamingDetector:
    return StreamingDetector(model_path)


# ------------------------------------------------------------------ analysis
@dataclass
class Analysis:
    fps: float
    frames: list
    scores: np.ndarray
    alarms: np.ndarray
    z_preds: np.ndarray
    z_apps: np.ndarray
    patch_zs: list
    armed: np.ndarray
    thr: float
    grid: tuple


def decode_video(path: str, max_frames: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("OpenCV could not read this video. Try an MP4 (H.264) or AVI file.")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if len(frames) < 2:
        raise ValueError("The video needs at least two readable frames.")
    return frames, fps, total


def alarm_segments(alarms: np.ndarray) -> list[tuple[int, int]]:
    segs, start = [], None
    for t, a in enumerate(alarms):
        if a and start is None:
            start = t
        if not a and start is not None:
            segs.append((start, t - 1)); start = None
    if start is not None:
        segs.append((start, len(alarms) - 1))
    return segs


def _pixel_diff(a: np.ndarray, b: np.ndarray, scale: int = 64) -> float:
    """Cheap mean absolute pixel difference between two BGR frames, normalised to [0, 1].
    Downscales to `scale` px on the short side before comparing — fast and noise-robust."""
    h, w = a.shape[:2]
    s = scale / min(h, w)
    th, tw = max(1, int(h * s)), max(1, int(w * s))
    fa = cv2.resize(a, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    fb = cv2.resize(b, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return float(np.mean(np.abs(fa - fb)))


def _select_frames(frames: list, stride: int, spike_thr: float) -> list[int]:
    """Hybrid frame selection: regular heartbeat every `stride` frames PLUS any frame
    whose pixel difference from the last selected frame exceeds `spike_thr`.

    Guarantees:
    - Frame 0 is always included (warm-up anchor).
    - Every `stride`-th frame is included (catches static anomalies).
    - Any frame with large scene change is included (catches sudden anomalies).
    - No frame is included twice.
    """
    n = len(frames)
    selected = set()
    selected.add(0)

    # Regular heartbeat
    for i in range(0, n, max(1, stride)):
        selected.add(i)

    # Spike detection: compare each frame to the immediately preceding frame.
    # prev always advances one step so we catch any sudden per-frame change.
    if spike_thr > 0.0:
        for i in range(1, n):
            if _pixel_diff(frames[i], frames[i - 1], scale=64) >= spike_thr:
                selected.add(i)

    return sorted(selected)


def run_analysis(upload, det: StreamingDetector, max_frames: int,
                 frame_stride: int = 2, spike_thr: float = 0.05,
                 cache_salt: str = "") -> dict:
    """Score the uploaded clip with hybrid adaptive + fixed-stride frame sampling.

    - Every `frame_stride`-th frame is always scored (heartbeat — catches static
      anomalies that show low inter-frame change after onset).
    - Any frame whose mean absolute pixel difference from the previous frame
      exceeds `spike_thr` is also scored (spike — catches sudden scene changes
      like a cyclist entering the frame).
    - Skipped frames are forward-filled from the most recent scored frame so the
      score timeline and frame inspector stay aligned with the original video.
    - Alarm recomputation (threshold/sustain changes) is done in recompute_alarms()
      without re-scoring.
    """
    key = (hashlib.sha1(upload.getvalue()).hexdigest(), max_frames,
           frame_stride, spike_thr, cache_salt)
    if st.session_state.get("analysis_key") == key:
        return st.session_state["analysis"]

    suffix = Path(upload.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(upload.getvalue()); tmp.close()
        frames, fps, total = decode_video(tmp.name, max_frames)
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    n = len(frames)
    det.reset()

    sampled = _select_frames(frames, frame_stride, spike_thr)
    n_sampled = len(sampled)
    sampled_set = set(sampled)

    scores_raw   = {}
    z_preds_raw  = {}
    z_apps_raw   = {}
    patch_zs_raw = {}

    bar = st.progress(0, text="Scoring frames…")
    for step, i in enumerate(sampled):
        r = det.step(frames[i])
        scores_raw[i]   = r["score"]
        z_preds_raw[i]  = r["z_pred"]
        z_apps_raw[i]   = r["z_app"]
        patch_zs_raw[i] = r["patch_z"]
        bar.progress((step + 1) / n_sampled,
                     text=f"Frame {i + 1}/{n} · {step + 1}/{n_sampled} scored")
    bar.empty()

    # Forward-fill skipped frames from the last scored frame
    scores_ff   = np.zeros(n, dtype=np.float32)
    z_preds_ff  = np.zeros(n, dtype=np.float32)
    z_apps_ff   = np.zeros(n, dtype=np.float32)
    patch_zs_ff = [None] * n
    last_i = sampled[0]
    for i in range(n):
        if i in sampled_set:
            last_i = i
        scores_ff[i]   = scores_raw[last_i]
        z_preds_ff[i]  = z_preds_raw[last_i]
        z_apps_ff[i]   = z_apps_raw[last_i]
        patch_zs_ff[i] = patch_zs_raw[last_i]

    # Spike frames are marked in sampled_set for display in the timeline
    heartbeat_set = set(range(0, n, max(1, frame_stride)))
    spike_set = sampled_set - heartbeat_set

    armed = np.arange(n) >= (det.step_frames * frame_stride)

    a = Analysis(
        fps=fps, frames=frames,
        scores=scores_ff,
        alarms=np.zeros(n, dtype=bool),
        z_preds=z_preds_ff,
        z_apps=z_apps_ff,
        patch_zs=patch_zs_ff,
        armed=armed, thr=det.thr, grid=det.grid,
    )
    result = dict(
        a=a, segments=[], total=total, name=upload.name,
        frame_stride=frame_stride, spike_thr=spike_thr,
        n_scored=n_sampled, n_spike=len(spike_set),
        spike_frames=sorted(spike_set),
    )
    st.session_state.update(analysis_key=key, analysis=result,
                            frame_i=min(det.step_frames, n - 1))
    return result


def recompute_alarms(result: dict, thr: float, sustain: int) -> None:
    a: Analysis = result["a"]
    raw_alarms = alarm_sequence(a.scores, thr, sustain)
    raw_alarms[~a.armed] = False
    a.alarms = raw_alarms
    a.thr = float(thr)
    result["segments"] = alarm_segments(a.alarms)


# ------------------------------------------------------------------ rendering
def render_frame(frame_bgr: np.ndarray, patch_z: np.ndarray, grid: tuple,
                 score: float, thr: float, alarm: bool, kind: str, size: int = 448) -> bytes:
    H, W = frame_bgr.shape[:2]
    heat = heatmap_from_patches(patch_z.flatten(), grid, (H, W))
    if kind == "orig":
        img = cv2.resize(frame_bgr, (size, size), interpolation=cv2.INTER_AREA)
    elif kind == "heat":
        norm = np.clip(heat / 6.0, 0, 1)
        col = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        img = cv2.resize(col, (size, size), interpolation=cv2.INTER_AREA)
    else:
        over = render_overlay(frame_bgr, heat, score, thr, alarm)
        img = cv2.resize(over, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


# ------------------------------------------------------------------ small UI helpers
def stretch(fn, *args, **kw):
    try:
        return fn(*args, width="stretch", **kw)
    except TypeError:
        return fn(*args, use_container_width=True, **kw)


def kpi(col, cls, label, big, sub):
    col.markdown(f'<div class="kpi {cls}"><small>{label}</small><b>{big}</b><span>{sub}</span></div>',
                 unsafe_allow_html=True)


def section_title(title: str, lead: str = ""):
    st.markdown(f"### {title}")
    if lead:
        st.markdown(f'<div class="section-lead">{lead}</div>', unsafe_allow_html=True)


def score_chart(a: Analysis, segments, cur: int, spike_frames: list | None = None):
    n = len(a.scores)
    df = pd.DataFrame({
        "frame": np.arange(n),
        "time_s": np.arange(n) / a.fps,
        "score": a.scores,
        "z_pred": a.z_preds,
        "z_app": a.z_apps,
    })
    x = alt.X("frame:Q", title=f"frame  ({n / a.fps:.1f} s at {a.fps:.1f} fps)",
              scale=alt.Scale(domain=[0, max(n - 1, 1)]),
              axis=alt.Axis(grid=False, labelFontSize=11, titleFontSize=11, titlePadding=10))
    y = alt.Y("score:Q", title="causal score (EMA)",
              axis=alt.Axis(grid=True, gridOpacity=0.15, labelFontSize=11, titleFontSize=11, titlePadding=10))
    layers = []
    warm_end = int(a.armed.argmax()) if a.armed.any() else 0
    if warm_end > 0:
        warm = pd.DataFrame({"s": [0], "e": [warm_end]})
        layers.append(alt.Chart(warm).mark_rect(color="#94a3b8", opacity=0.12).encode(x="s:Q", x2="e:Q"))
    if segments:
        bands = pd.DataFrame({"s": [s for s, _ in segments], "e": [e + 1 for _, e in segments]})
        layers.append(alt.Chart(bands).mark_rect(color="#dc2626", opacity=0.14).encode(x="s:Q", x2="e:Q"))
    # Spike frames: small amber tick marks along the bottom of the chart
    if spike_frames:
        spk_df = pd.DataFrame({"frame": spike_frames, "y": [float(a.scores.min())] * len(spike_frames)})
        layers.append(alt.Chart(spk_df).mark_tick(
            color="#f59e0b", thickness=1, size=8, opacity=0.55
        ).encode(x=alt.X("frame:Q"), y=alt.Y("y:Q", title="")))
    layers.append(alt.Chart(df).mark_line(color="#2563eb", strokeWidth=2).encode(
        x=x, y=y,
        tooltip=[alt.Tooltip("frame:Q"),
                 alt.Tooltip("time_s:Q", format=".2f", title="seconds"),
                 alt.Tooltip("score:Q", format=".2f"),
                 alt.Tooltip("z_pred:Q", format=".2f"),
                 alt.Tooltip("z_app:Q", format=".2f")]))
    layers.append(alt.Chart(pd.DataFrame({"y": [a.thr]})).mark_rule(
        color="#dc2626", strokeDash=[5, 4], strokeWidth=1.4).encode(y="y:Q"))
    layers.append(alt.Chart(pd.DataFrame({"x": [cur]})).mark_rule(
        color="#64748b", strokeWidth=1.2, opacity=0.6).encode(x="x:Q"))
    return alt.layer(*layers).properties(height=280).configure_view(strokeWidth=0)


def jump(frame: int):
    st.session_state.frame_i = frame


# ------------------------------------------------------------------ overlay video
def generate_overlay_video(a: Analysis, fps: float) -> bytes:
    """Render an overlay MP4 from already-computed analysis data.

    Uses the cached frames, patch heatmaps, scores and alarms — no model
    re-run or DINOv2 forward pass needed. Only image rendering operations.
    """
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp_out.close()
        H, W = a.frames[0].shape[:2]
        writer = cv2.VideoWriter(
            tmp_out.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)
        )
        bar = st.progress(0, text="Rendering overlay video…")
        n = len(a.frames)
        for i, frame in enumerate(a.frames):
            heat = heatmap_from_patches(a.patch_zs[i].flatten(), a.grid, (H, W))
            writer.write(render_overlay(frame, heat, float(a.scores[i]),
                                        a.thr, bool(a.alarms[i])))
            if i % 15 == 0:
                bar.progress((i + 1) / n, text=f"Rendering frame {i + 1}/{n}…")
        writer.release()
        bar.progress(1.0, text=f"Done — {n} frames rendered.")
        bar.empty()
        return Path(tmp_out.name).read_bytes()
    finally:
        Path(tmp_out.name).unlink(missing_ok=True)


# ------------------------------------------------------------------ Analyse tab
def tab_analyse(det: StreamingDetector, max_frames: int, frame_stride: int = 2,
                spike_thr: float = 0.05, cache_salt: str = ""):
    section_title(
        "Analyse a video",
        "Upload a short clip. Each frame is scored using only frames before it — alarms could fire live. "
        "The threshold is fixed from normal validation footage, never fitted to your upload.",
    )
    upload = st.file_uploader(
        "Upload a pedestrian or street video",
        type=["mp4", "avi", "mov", "mkv"],
        help="MP4 (H.264) works best. Video is processed locally on this machine.",
        label_visibility="collapsed",
    )
    if upload is None:
        st.markdown(
            '<div class="empty-upload">'
            '<span class="ico">▲</span>'
            '<b>Drop a video above to begin</b>'
            '<span>MP4, AVI, MOV or MKV · processed locally · '
            'early frames show <i>warming up</i> while the temporal buffer fills.</span>'
            '</div>', unsafe_allow_html=True
        )
        return

    try:
        res = run_analysis(upload, det, int(max_frames),
                           frame_stride=frame_stride, spike_thr=spike_thr,
                           cache_salt=cache_salt)
    except Exception as exc:
        st.error(f"Could not analyse the video: {exc}")
        return

    recompute_alarms(res, det.thr, int(det.cfg.get("sustain", 3)))
    a, segs = res["a"], res["segments"]
    if segs and st.session_state.get("last_segs_key") != (res["name"], segs[0][0]):
        st.session_state.frame_i = segs[0][0]
        st.session_state.last_segs_key = (res["name"], segs[0][0])

    n = len(a.scores)
    n_scored = res.get("n_scored", n)
    fs = res.get("frame_stride", 1)

    if res["total"] and res["total"] > n:
        st.warning(
            f"Only the first {n:,} of {res['total']:,} frames were analysed "
            f"(see **Max frames** in the sidebar)."
        )
    n_spike = res.get("n_spike", 0)
    s_thr   = res.get("spike_thr", 0.0)
    if fs > 1 or n_spike > 0:
        heartbeat_count = n_scored - n_spike
        parts = [f"{n_scored:,} of {n:,} frames scored ({100*n_scored/n:.0f}%)"]
        parts.append(f"heartbeat every {fs} frames ({heartbeat_count:,} frames)")
        if s_thr > 0.0:
            parts.append(f"+ {n_spike:,} spike frames (pixel diff > {s_thr:.2f})")
        parts.append(f"max extra delay {1000/a.fps*(fs-1):.0f} ms")
        st.info("Adaptive sampling: " + " · ".join(parts))

    peak = int(np.argmax(np.where(a.armed, a.scores, -np.inf)))

    # ---------- hero verdict card
    if segs:
        hero_cls, hero_ic = "alarm", "!"
        hero_title = "Alarm raised"
        hero_sub = (f"{len(segs)} event{'s' if len(segs) > 1 else ''} · "
                    f"{int(a.alarms.sum())} frames above threshold · "
                    f"first at {segs[0][0] / a.fps:.2f}s")
    else:
        hero_cls, hero_ic = "clear", "✓"
        hero_title = "No alarm"
        hero_sub = "No score exceeded the fixed threshold for the required duration."
    st.markdown(
        f'<div class="hero {hero_cls}">'
        f'<div class="hero-main">'
        f'<div class="hero-icon">{hero_ic}</div>'
        f'<div class="hero-txt"><b>{hero_title}</b><span>{hero_sub}</span></div>'
        f'</div>'
        f'<div class="hero-meta">'
        f'<div><small>Peak score</small><b>{a.scores[peak]:.2f}</b></div>'
        f'<div><small>Threshold</small><b>{a.thr:.2f}</b></div>'
        f'<div><small>Analysed</small><b>{n:,} frames</b></div>'
        f'<div><small>Duration</small><b>{n / a.fps:.1f}s · {a.fps:.0f} fps</b></div>'
        f'</div>'
        f'</div>', unsafe_allow_html=True
    )

    score_tab, frame_tab = st.tabs(["Score timeline", "Frame inspector"])
    cur = int(st.session_state.get("frame_i", 0))

    with score_tab:
        st.markdown(
            '<div class="section-lead">'
            'Dashed line: alarm threshold · Red bands: alarm on · Grey band: warm-up · '
            'Grey line: inspected frame · Amber ticks: spike-sampled frames (large scene change).'
            '</div>', unsafe_allow_html=True
        )
        stretch(st.altair_chart, score_chart(a, segs, min(cur, n - 1),
                                              spike_frames=res.get("spike_frames")))

        if segs:
            st.markdown("#### Alarm events")
            st.markdown('<div class="caption-sm">Click an event to jump to that frame in the inspector.</div>',
                        unsafe_allow_html=True)
            cols = st.columns(min(len(segs), 4))
            for i, (s, e) in enumerate(segs[:8]):
                cols[i % len(cols)].button(
                    f"{s / a.fps:.2f}s · {(e - s + 1) / a.fps:.1f}s · peak {a.scores[s:e + 1].max():.1f}",
                    key=f"ev{i}", on_click=jump, args=(s,),
                )

        export = pd.DataFrame({
            "frame": np.arange(n),
            "time_s": np.round(np.arange(n) / a.fps, 3),
            "armed": a.armed.astype(int),
            "score_ema": np.round(a.scores, 4),
            "z_pred": np.round(a.z_preds, 4),
            "z_app": np.round(a.z_apps, 4),
            "alarm": a.alarms.astype(int),
        })
        dl1, dl2 = st.columns([1, 1])
        dl1.download_button(
            "⬇ Download per-frame scores (CSV)",
            export.to_csv(index=False),
            file_name=f"{Path(res['name']).stem}_scores.csv",
            mime="text/csv",
        )

        st.markdown("---")
        st.markdown("#### Overlay video")
        st.markdown(
            '<div class="section-lead">'
            'Render the full uploaded clip with the heatmap, score, threshold and alarm border '
            'burned into every frame — the same format as the Kaggle training demo. '
            'Uses the current threshold and sustain settings.'
            '</div>', unsafe_allow_html=True,
        )
        if st.button("Generate overlay video", type="primary"):
            try:
                video_bytes = generate_overlay_video(a, a.fps)
                st.session_state["overlay_video"] = video_bytes
                st.session_state["overlay_name"] = Path(res["name"]).stem
            except Exception as exc:
                st.error(f"Video generation failed: {exc}")

        if "overlay_video" in st.session_state:
            st.video(st.session_state["overlay_video"])
            st.download_button(
                "⬇ Download overlay video (MP4)",
                st.session_state["overlay_video"],
                file_name=f"{st.session_state.get('overlay_name', 'output')}_overlay.mp4",
                mime="video/mp4",
            )

    with frame_tab:
        nav = st.columns([1, 1, 10])
        nav[0].button("‹ Prev", on_click=jump, args=(max(cur - 1, 0),), disabled=cur <= 0)
        nav[1].button("Next ›", on_click=jump, args=(min(cur + 1, n - 1),), disabled=cur >= n - 1)
        frame_i = st.slider("Inspect frame", 0, n - 1, key="frame_i", label_visibility="collapsed")
        fi = frame_i

        state = "WARMING UP" if not a.armed[fi] else ("ALARM" if a.alarms[fi] else "MONITORING")
        cls = "alarm" if state == "ALARM" else ("warm" if state == "WARMING UP" else "ok")
        st.markdown(
            f'<div class="insp-head">'
            f'<span class="pill {cls}">{state}</span>'
            f'<span class="insp-meta">'
            f'Frame <b>{fi}</b><span class="sep">·</span>'
            f'<b>{fi / a.fps:.2f}s</b><span class="sep">·</span>'
            f'Score <b>{a.scores[fi]:.2f}</b> / threshold <b>{a.thr:.2f}</b>'
            f'<span class="sep">·</span>'
            f'z_pred <b>{a.z_preds[fi]:+.2f}</b><span class="sep">·</span>'
            f'z_app <b>{a.z_apps[fi]:+.2f}</b>'
            f'</span>'
            f'</div>', unsafe_allow_html=True,
        )

        cols = st.columns(len(KINDS))
        for col, (kind, caption) in zip(cols, KINDS):
            img = render_frame(
                a.frames[fi], a.patch_zs[fi], a.grid,
                float(a.scores[fi]), a.thr, bool(a.alarms[fi]),
                kind, size=420,
            )
            stretch(col.image, img, caption=caption)
        st.markdown(
            '<div class="caption-sm" style="margin-top:.75rem">'
            'Heatmap: fused per-patch z-scores. Overlay border: red when alarmed, green otherwise. '
            'A heuristic localiser, not a validated mask.'
            '</div>', unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ Model tab
def tab_model(det: StreamingDetector):
    section_title(
        "Model",
        "Frozen DINOv2 ViT-S/14 features · causal spatio-temporal Transformer predictor · "
        "non-parametric appearance bank.",
    )

    m = {}
    if KAGGLE_RESULTS.is_file():
        m = json.loads(KAGGLE_RESULTS.read_text()).get("metrics", {})

    st.markdown("#### Model profile")
    a, b, c, d = st.columns(4)
    a.metric("Head params", f"{m.get('head_params_M', 4.53):.2f}M", help="Trainable")
    b.metric("Backbone params", f"{m.get('backbone_params_M', 21.7):.1f}M", help="Frozen DINOv2")
    c.metric("Streaming FPS", f"{m.get('stream_fps', 59.3):.0f}", help="Batch 1, end-to-end")
    d.metric("Threshold", f"{det.thr:.3f}",
             help=f"Current operating point · sustain {int(det.cfg.get('sustain', 3))}")

    st.markdown("#### Benchmark · ShanghaiTech Campus test set")
    st.markdown(
        '<div class="section-lead">107 videos · 130 anomalous events · single-seed training run.</div>',
        unsafe_allow_html=True,
    )
    r1, r2, r3, r4, r5 = st.columns(5)
    r1.metric("AUC micro (causal)", f"{m.get('AUC_micro_causal_fused', 0.647):.3f}",
              help="All test frames concatenated, causal EMA. Headline deployable number.")
    r2.metric("AUC per-video (lit.)", f"{m.get('AUC_micro_pervideo_norm (literature-style)', 0.772):.3f}",
              help="Per-video min-max + Gaussian smoothing. Literature-style only; not deployable.")
    r3.metric("AUC macro (causal)", f"{m.get('AUC_macro_causal_fused', 0.847):.3f}",
              help="Mean of per-video AUCs (videos with both classes).")
    r4.metric("Pixel AUC", f"{m.get('AUC_pixel', 0.957):.3f}",
              help="Fused patch z-map vs pixel-level ground-truth masks.")
    r5.metric("Detection rate (TTD)", f"{m.get('TTD_detection_rate', 0.5):.0%}",
              help="Fraction of annotated anomaly segments detected at the baseline p99 threshold.")

    st.markdown("#### Notes on the operating point")
    st.markdown(
        '<div class="note">The <b>threshold</b> is fixed on held-out <b>normal</b> validation video - '
        'no test labels used to pick it.</div>'
        '<div class="note neg">At the training threshold, the test-set false-alarm rate is high because '
        'normal-but-novel motions (occlusions, scene changes) exceed the threshold across all 13 scenes. '
        'For a specific camera, raise the threshold (sidebar) or run <b>Per-camera calibration</b>.</div>'
        '<div class="note">The <b>appearance stream</b> can be extended with the target camera\'s own '
        'normal patches at calibration time - no retraining needed.</div>',
        unsafe_allow_html=True,
    )

    with st.expander("How the model works"):
        st.markdown("""
**Temporal stream.** A 4-block divided space-time Transformer takes the DINOv2 patch features of the
last 8 frames (step 2) and predicts the next frame's features. Prediction error in feature space
reacts to *what moved* and *how*, not pixel noise.

**Appearance stream.** Per-patch cosine distance to a 50 000-prototype coreset of normal DINOv2
features (PatchCore-style). Catches novel objects even when static.

**Fusion.** Both streams are z-normalised with statistics from held-out normal video, then averaged
by `fuse_w`. A causal EMA smooths the frame score. An alarm triggers when the EMA stays above the
threshold for `sustain` consecutive frames.

**Localisation.** The per-patch fused z-scores are upsampled to frame resolution to produce the
heatmap shown in the inspector.
        """)


# ------------------------------------------------------------------ Results tab
def tab_results():
    section_title("Training results", "From the Kaggle run (ShanghaiTech Campus · 20 epochs).")

    if not KAGGLE_RESULTS.is_file():
        st.info("`results.json` not found in `kaggle_outputs/`. Run the Kaggle notebook to generate it.")
        return
    m = json.loads(KAGGLE_RESULTS.read_text()).get("metrics", {})

    rows = [
        ("Frame AUC micro, causal fused (deployable)",   f"{m.get('AUC_micro_causal_fused', ''):.4f}"),
        ("Frame AUC micro, pred-only",                    f"{m.get('AUC_micro_causal_pred_only', ''):.4f}"),
        ("Frame AUC micro, app-only",                     f"{m.get('AUC_micro_causal_app_only', ''):.4f}"),
        ("Frame AUC per-video norm (literature-style)",   f"{m.get('AUC_micro_pervideo_norm (literature-style)', ''):.4f}"),
        ("Frame AUC macro, causal fused",                 f"{m.get('AUC_macro_causal_fused', ''):.4f}"),
        ("Pixel AUC",                                     f"{m.get('AUC_pixel', ''):.4f}"),
        ("TTD detection rate (p99 threshold)",            f"{m.get('TTD_detection_rate', ''):.0%}"),
        ("TTD mean delay (frames)",                       f"{m.get('TTD_delay_mean_frames', ''):.1f}"),
        ("TTD median delay (frames)",                     f"{m.get('TTD_delay_median_frames', ''):.0f}"),
        ("False alarms / hour (p99 threshold)",           f"{m.get('TTD_false_alarms_per_hour', ''):.0f}"),
        ("Streaming FPS (batch 1)",                       f"{m.get('stream_fps', ''):.1f}"),
        ("Head parameters (M)",                           f"{m.get('head_params_M', ''):.2f}"),
        ("Backbone parameters (M)",                       f"{m.get('backbone_params_M', ''):.2f}"),
    ]
    stretch(st.dataframe,
            pd.DataFrame(rows, columns=["Metric", "Value"]),
            hide_index=True)

    tc = ROOT / "kaggle_outputs" / "train_history.csv"
    if tc.is_file():
        st.markdown("#### Training curve")
        df = pd.read_csv(tc)
        base = float(df["val_copy_baseline"].iloc[0])
        base_df = pd.DataFrame({"y": [base]})
        chart = alt.layer(
            alt.Chart(df).mark_line(color="#2563eb", strokeWidth=2).encode(
                x=alt.X("epoch:Q", title="epoch",
                        axis=alt.Axis(grid=False, labelFontSize=11, titleFontSize=11)),
                y=alt.Y("val:Q", title="validation loss",
                        axis=alt.Axis(grid=True, gridOpacity=.15, labelFontSize=11, titleFontSize=11)),
                tooltip=["epoch:Q",
                         alt.Tooltip("val:Q", format=".5f"),
                         alt.Tooltip("train:Q", format=".5f")],
            ),
            alt.Chart(df).mark_line(color="#2563eb", opacity=0.25, strokeDash=[4, 4]).encode(
                x="epoch:Q", y="train:Q"),
            alt.Chart(base_df).mark_rule(color="#dc2626", strokeDash=[5, 3]).encode(y="y:Q"),
        ).properties(height=260).configure_view(strokeWidth=0)
        stretch(st.altair_chart, chart)
        st.markdown(
            '<div class="section-lead">'
            'Solid: validation loss · Dashed blue: training loss · Red: copy-last-frame baseline. '
            'The model drops below the baseline from epoch 1.'
            '</div>', unsafe_allow_html=True
        )

    img_path = ROOT / "kaggle_outputs" / "test_score_curves.png"
    if img_path.is_file():
        st.markdown("#### Score curves · four most anomalous test videos")
        stretch(st.image, str(img_path),
                caption="Causal anomaly score (blue), ground-truth label (red band), threshold (dashed).")


# ------------------------------------------------------------------ calibration
def do_calibration(det: StreamingDetector, upload, max_frames: int, extend_bank: bool,
                   thr_pct: float) -> dict:
    suffix = Path(upload.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(upload.getvalue()); tmp.close()
        frames, _, total = decode_video(tmp.name, max_frames)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    bar = st.progress(0, text=f"Calibrating on {len(frames)} normal frames…")
    out = det.calibrate(frames, extend_bank=extend_bank, thr_pct=thr_pct)
    bar.empty()
    return {"n_frames": len(frames), "total_frames": total, **out}


# ------------------------------------------------------------------ sidebar
def build_sidebar(det: StreamingDetector, baseline_thr: float, model_path: str) -> tuple[int, int, float, str]:
    """Render the sidebar, mutate det.thr / det.cfg in place, return (max_frames, frame_stride, cache_salt)."""
    with st.sidebar:
        st.markdown("## Setup")
        max_frames = st.number_input("Max upload frames", 20, 2000, 300, step=10,
                                     help="Hard cap on how many frames to analyse per upload.")
        frame_stride = st.select_slider(
            "Heartbeat stride",
            options=[1, 2, 3, 4, 6],
            value=2,
            help=(
                "Score every Nth frame regardless of scene change (the heartbeat). "
                "Catches static anomalies that persist with low inter-frame change. "
                "Stride 2 matches the model's training frame_step and is the recommended default."
            ),
        )
        spike_thr = st.slider(
            "Spike threshold",
            min_value=0.0, max_value=0.3,
            value=0.05, step=0.01,
            help=(
                "Also score any frame whose mean absolute pixel difference from the previous "
                "frame exceeds this value (0 = disabled). Catches sudden scene changes — a "
                "cyclist entering, a vehicle appearing — even between heartbeat frames. "
                "Computed on a 64px thumbnail so it costs almost nothing."
            ),
        )
        with st.expander("Change model file"):
            new_path = st.text_input("vad_model.pt path", value=model_path,
                                     placeholder="checkpoint/vad_model.pt",
                                     label_visibility="collapsed")
            if new_path != model_path:
                st.caption("Reload the page after changing the path.")

        st.markdown("---")
        st.markdown("## Operating point")
        st.caption(
            "Trade-off: higher values = fewer false alarms, slower detection. "
            "Changes apply instantly — no re-scoring needed."
        )

        thr_lo = max(0.5, baseline_thr - 3.0)
        thr_hi = baseline_thr + 3.0
        new_thr = st.slider("Alarm threshold",
                            float(thr_lo), float(thr_hi), float(det.thr), step=0.05,
                            help="Baseline = p99 of normal validation scores.")
        new_sustain = st.slider("Sustain (frames)", 1, 10,
                                int(det.cfg.get("sustain", 3)),
                                help="Consecutive above-threshold frames before alarming.")
        det.thr = float(new_thr)
        det.cfg["sustain"] = int(new_sustain)

        q1, q2, q3 = st.columns(3)
        if q1.button("p99", help="Baseline"):
            det.thr = float(baseline_thr); st.rerun()
        if q2.button("p99.5", help="Baseline + 0.5"):
            det.thr = float(baseline_thr + 0.5); st.rerun()
        if q3.button("p99.9", help="Baseline + 1.5 · much quieter"):
            det.thr = float(baseline_thr + 1.5); st.rerun()

        st.markdown("---")
        st.markdown("## Per-camera calibration")
        st.caption(
            "Upload normal footage from your target camera to re-estimate statistics, threshold, "
            "and (optionally) extend the appearance bank. No retraining."
        )
        cal_upload = st.file_uploader(
            "Normal clip from target camera",
            type=["mp4", "avi", "mov", "mkv"], key="cal_upload",
            label_visibility="collapsed",
        )
        extend_bank = st.checkbox("Extend appearance bank", value=True,
                                  help="First 70% of frames feed the bank, last 30% re-estimate stats.")
        cal_pct = st.slider("Threshold percentile", 95.0, 99.9,
                            float(det.cfg.get("thr_pct", 99.0)), step=0.1)
        cal_max = st.number_input("Max calibration frames", 100, 10000, 1500, step=100)

        if cal_upload is not None:
            if st.button("Calibrate now", type="primary"):
                try:
                    out = do_calibration(det, cal_upload, int(cal_max), extend_bank, float(cal_pct))
                    st.success(
                        f"Calibrated · {out['n_frames']} frames · "
                        f"threshold {out['threshold']:.3f} · bank {out['bank_size']:,}"
                    )
                    st.session_state.cache_salt = hashlib.sha1(
                        (str(out['bank_size']) + str(out['threshold'])).encode()
                    ).hexdigest()[:8]
                    st.session_state.baseline_thr = float(out["threshold"])
                    st.rerun()
                except Exception as exc:
                    st.error(f"Calibration failed: {exc}")

        if st.button("↺ Reset to factory threshold"):
            det.thr = float(st.session_state.baseline_thr)
            st.rerun()

        st.markdown("---")
        with st.expander("About this demo"):
            st.markdown("""
Causal, frame-by-frame anomaly detector. The score of frame *t* uses only frames ≤ *t*, so every
alarm could have fired live.

Threshold is fixed from **normal** validation footage and never refitted to your upload.

Early frames show *warming up* while the temporal ring buffer fills. The appearance stream is
active from frame 0.
            """)

        return int(max_frames), int(frame_stride), float(spike_thr), st.session_state.get("cache_salt", "base")


# ------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title="Crowd Anomaly Detection", page_icon="🎥",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)

    model_path = model_path_default()
    if not Path(model_path).is_file():
        st.title("Causal Crowd Anomaly Detection")
        st.error(
            f"Model not found at `{model_path}`. "
            "Copy `checkpoint/vad_model.pt` from `kaggle_outputs/vad_export/` or set the path in the sidebar."
        )
        return

    try:
        det = load_detector(model_path)
    except Exception as exc:
        st.title("Causal Crowd Anomaly Detection")
        st.error(f"Could not load the model: {exc}")
        return

    baseline_thr = st.session_state.setdefault("baseline_thr", float(det.thr))
    st.session_state.setdefault("cache_salt", "base")

    max_frames, frame_stride, spike_thr, cache_salt = build_sidebar(det, baseline_thr, model_path)

    # ---------- page header: title + lead + compact status strip
    st.markdown(
        '<div class="page-head">'
        '<h1>Causal Crowd Anomaly Detection</h1>'
        '<p class="app-sub">'
        'Unsupervised, frame-by-frame anomaly detection for fixed pedestrian and street cameras. '
        'Flags unusual regions, never individuals - alarms are prompts for human review.'
        '</p>'
        f'<div class="status-bar">'
        f'<span><span class="dot"></span><b>Model ready</b></span>'
        f'<span class="sep">·</span>'
        f'<span><span class="lab">Arch</span>DINOv2 + ST-Predictor</span>'
        f'<span class="sep">·</span>'
        f'<span><span class="lab">Bank</span><b>{det.bank.shape[0]:,}</b></span>'
        f'<span class="sep">·</span>'
        f'<span><span class="lab">Threshold</span><b>{det.thr:.3f}</b></span>'
        f'<span class="sep">·</span>'
        f'<span><span class="lab">Sustain</span><b>{int(det.cfg.get("sustain", 3))}</b></span>'
        f'<span class="sep">·</span>'
        f'<span><span class="lab">Device</span>{str(det.dev).upper()}</span>'
        f'</div>'
        '</div>', unsafe_allow_html=True
    )

    t1, t2, t3 = st.tabs(["Analyse", "Model", "Results"])
    with t1:
        tab_analyse(det, max_frames, frame_stride=frame_stride,
                    spike_thr=spike_thr, cache_salt=cache_salt)
    with t2:
        tab_model(det)
    with t3:
        tab_results()


if __name__ == "__main__":
    main()
