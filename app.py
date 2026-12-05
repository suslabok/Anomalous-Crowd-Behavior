"""Interactive, causal anomaly-detection demo (Streamlit).

Run from the repository root after installing requirements::

    streamlit run app.py

The app uses the checkpoint in ``checkpoint/`` and the matching ``evals/<run>/`` folder written by ``scripts/evaluate.py``
(or the paths in ``config.py`` / the sidebar). It never invents a threshold: the normalizer, threshold, smoothing and
persistence are the ones frozen by ``evaluate.py`` for that checkpoint. Inference code lives in ``vad/inference.py``.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from vad.inference import (alarm_segments, analyze, decode_video, heat_scale, load_deployment as _load_deployment,  # noqa: F401
                           predictor_state_dict, render, validate_artifacts)

ROOT = Path(__file__).resolve().parent
KINDS = [("orig", "Uploaded frame"), ("pred", "Predicted from the past"), ("heat", "Error heatmap"), ("overlay", "Localisation (box while alarm)")]

CSS = """
<style>
.block-container{padding-top:2.2rem;max-width:1200px}
.kpi{border:1px solid rgba(128,128,128,.28);border-radius:14px;padding:14px 16px;background:rgba(128,128,128,.07);height:100%}
.kpi small{opacity:.7;display:block}.kpi b{font-size:1.5rem;display:block;line-height:1.3}.kpi span{font-size:.8rem;opacity:.7}
.kpi.alarm{border-color:#c8553d;background:rgba(200,85,61,.12)}.kpi.alarm b{color:#e0674d}
.kpi.clear b{color:#2e9f72}
.pill{display:inline-block;padding:3px 12px;border-radius:999px;font-weight:700;font-size:.78rem;letter-spacing:.03em;background:rgba(128,128,128,.2)}
.pill.alarm{background:#c8553d;color:#fff}.pill.ok{background:rgba(46,159,114,.2);color:#2e9f72}
.note{border-left:3px solid #4b86b8;padding:2px 0 2px 12px;margin:10px 0}.note.neg{border-color:#c8553d}
footer{visibility:hidden}
</style>
"""


# ------------------------------------------------------------------ configuration
# Cross-scene source: trained on ShanghaiTech (13 cameras). Ped2 U-Net is more accurate on Ped2 only.
PREFERRED = ("sht_unet_s16_e10_sa", "sht_unet_s16_e10_sa_shanghaitech_to_shanghaitech")


def _best_ckpt(folder: Path):
    ranked = sorted(p for p in folder.glob("*.ckpt") if p.name != "last.ckpt")
    if ranked:
        return ranked[0]
    last = folder / "last.ckpt"
    return last if last.is_file() else None


def _bundled_deployment():
    """Weights live in checkpoint/<run>/, not as loose files. Prefer the ShanghaiTech U-Net."""
    run, ev_name = PREFERRED
    ckpt = _best_ckpt(ROOT / "checkpoint" / run)
    ev = ROOT / "evals" / ev_name
    if ckpt and (ev / "metrics.json").is_file() and (ev / "normalizer.json").is_file():
        return str(ckpt), str(ev)
    for folder in sorted((ROOT / "checkpoint").iterdir()):
        if not folder.is_dir():
            continue
        ckpt = _best_ckpt(folder)
        if ckpt is None:
            continue
        matches = [p for p in (ROOT / "evals").glob(f"{folder.name}_*") if (p / "metrics.json").is_file() and (p / "normalizer.json").is_file()]
        if matches:
            return str(ckpt), str(sorted(matches)[0])
    return "", ""


def deployment_defaults():
    """Optional local settings from config.py (ignored if its paths do not exist), else the bundled ShanghaiTech U-Net."""
    checkpoint = eval_dir = ""
    label, max_frames = "", 300
    try:
        import config
        label = getattr(config, "MODEL_LABEL", "")
        max_frames = int(getattr(config, "MAX_VIDEO_FRAMES", 300))
        ckpt_path, ev_path = Path(config.FINAL_CHECKPOINT_PATH), Path(config.FINAL_EVAL_DIR)
        if not ckpt_path.is_absolute():
            ckpt_path, ev_path = ROOT / ckpt_path, ROOT / ev_path
        if ckpt_path.is_file() and ev_path.is_dir():
            checkpoint, eval_dir = str(ckpt_path), str(ev_path)
    except ImportError:
        pass
    checkpoint, eval_dir = os.getenv("VAD_DEMO_CHECKPOINT", checkpoint), os.getenv("VAD_DEMO_EVAL_DIR", eval_dir)
    if not (checkpoint and eval_dir):
        checkpoint, eval_dir = _bundled_deployment()
    if not label and eval_dir:
        label = Path(eval_dir).name.split("_to_")[0]
    return {"checkpoint": checkpoint, "eval_dir": eval_dir, "label": label or "Model", "max_frames": max_frames}


@st.cache_resource(show_spinner="Loading the selected checkpoint…")
def load_deployment(checkpoint: str, eval_dir: str, label: str):
    return _load_deployment(checkpoint, eval_dir, label)


# ------------------------------------------------------------------ analysis (cached, so moving the slider never re-scores)
def run_analysis(upload, dep, max_frames: int):
    key = (hashlib.sha1(upload.getvalue()).hexdigest(), str(dep.checkpoint), int(max_frames))
    if st.session_state.get("analysis_key") == key:
        return st.session_state["analysis"]
    suffix = Path(upload.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        tmp.write(upload.getvalue())
        tmp.close()
        frames, fps, size, total = decode_video(tmp.name, max_frames)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    bar = st.progress(0, text="Scoring frame by frame…")
    a = analyze(frames, fps, dep, source_size=size,
                progress=lambda d, n: bar.progress(d / n, text=f"Scored frame {d}/{n}"))
    bar.empty()
    result = dict(a=a, scale=heat_scale(a.err, a.armed), segments=alarm_segments(a.alarm), total=total, name=upload.name)
    st.session_state.update(analysis_key=key, analysis=result,
                            frame_i=result["segments"][0][0] if result["segments"] else min(dep.clip_len, len(a.score) - 1))
    return result


# ------------------------------------------------------------------ small UI helpers
def stretch(fn, *args, **kw):
    """Call a Streamlit widget with full-width layout on both old (use_container_width) and new (width='stretch') versions."""
    try:
        return fn(*args, width="stretch", **kw)
    except TypeError:
        return fn(*args, use_container_width=True, **kw)


def kpi(col, cls, label, big, sub):
    col.markdown(f'<div class="kpi {cls}"><small>{label}</small><b>{big}</b><span>{sub}</span></div>', unsafe_allow_html=True)


def score_chart(a, dep, segments, cur):
    n = len(a.score)
    df = pd.DataFrame({"frame": np.arange(n), "time_s": np.arange(n) / a.fps, "score": a.score})
    x = alt.X("frame:Q", title=f"frame  ({n / a.fps:.1f} s at {a.fps:.1f} fps)", scale=alt.Scale(domain=[0, max(n - 1, 1)]))
    layers = []
    warm = pd.DataFrame({"s": [0], "e": [dep.clip_len]})
    layers.append(alt.Chart(warm).mark_rect(color="gray", opacity=0.18).encode(x="s:Q", x2="e:Q"))
    if segments:
        bands = pd.DataFrame({"s": [s for s, _ in segments], "e": [e + 1 for _, e in segments]})
        layers.append(alt.Chart(bands).mark_rect(color="#c8553d", opacity=0.22).encode(x="s:Q", x2="e:Q"))
    layers.append(alt.Chart(df).mark_line(color="#4b86b8", strokeWidth=2).encode(
        x=x, y=alt.Y("score:Q", title="causal anomaly score"),
        tooltip=[alt.Tooltip("frame:Q"), alt.Tooltip("time_s:Q", format=".2f", title="seconds"), alt.Tooltip("score:Q", format=".2f")]))
    layers.append(alt.Chart(pd.DataFrame({"y": [dep.threshold]})).mark_rule(color="#c8553d", strokeDash=[6, 4], strokeWidth=1.6).encode(y="y:Q"))
    layers.append(alt.Chart(pd.DataFrame({"x": [cur]})).mark_rule(color="#888", strokeWidth=1.5).encode(x="x:Q"))
    return alt.layer(*layers).properties(height=260)


def jump(frame: int):
    st.session_state.frame_i = frame


# ------------------------------------------------------------------ tabs
def tab_analyse(dep, max_frames):
    st.caption("Upload a short clip. Each frame is predicted from the frames before it; where the prediction is badly wrong, something unusual is happening. "
               "Scores use only past frames, so an alarm could have been raised live.")
    upload = st.file_uploader("Upload a short crowd video", type=["mp4", "avi", "mov", "mkv"], help="MP4 (H.264) works best. Processed on this machine.")
    if upload is None:
        st.info("Choose a video to begin. The threshold is fixed from normal validation footage and is never fitted to your upload.")
        return
    try:
        res = run_analysis(upload, dep, int(max_frames))
    except Exception as exc:
        st.error(f"Could not analyse the video: {exc}")
        return
    a, segs = res["a"], res["segments"]
    n = len(a.score)
    if res["total"] and res["total"] > n:
        st.warning(f"Only the first {n} of {res['total']} frames were analysed (the 'Maximum uploaded frames' limit in the sidebar).")

    peak = int(np.argmax(np.where(a.armed, a.score, -np.inf)))
    c1, c2, c3, c4 = st.columns(4)
    if segs:
        kpi(c1, "alarm", "Verdict", "Alarm raised", f"{len(segs)} event(s), {int(a.alarm.sum())} frames above threshold")
        kpi(c2, "", "First alarm", f"{segs[0][0] / a.fps:.2f} s", f"frame {segs[0][0]}")
    else:
        kpi(c1, "clear", "Verdict", "No alarm", "under the fixed operating point")
        kpi(c2, "", "First alarm", "n/a", "nothing to report")
    kpi(c3, "", "Peak score", f"{a.score[peak]:.2f}", f"frame {peak} · threshold {dep.threshold:.2f}")
    kpi(c4, "", "Analysed", f"{n} frames", f"{n / a.fps:.1f} s at {a.fps:.1f} fps")
    st.write("")

    score_tab, frame_tab = st.tabs(["Score timeline", "Frame inspector"])
    cur = int(st.session_state.get("frame_i", 0))
    with score_tab:
        st.caption("Dashed line: fixed alarm threshold. Red bands: alarm on. Grey band: warm-up (history is padded, no alarm). Grey vertical line: the frame shown in the inspector.")
        stretch(st.altair_chart, score_chart(a, dep, segs, min(cur, n - 1)))
        if segs:
            st.markdown("**Alarm events** (jump to that frame in the inspector)")
            cols = st.columns(min(len(segs), 4))
            for i, (s, e) in enumerate(segs[:8]):
                cols[i % len(cols)].button(f"{s / a.fps:.2f} s · {(e - s + 1) / a.fps:.1f} s long · peak {a.score[s:e + 1].max():.1f}",
                                           key=f"ev{i}", on_click=jump, args=(s,))
        export = pd.DataFrame({"frame": np.arange(n), "time_s": np.round(np.arange(n) / a.fps, 3), "armed": a.armed.astype(int),
                               "raw_topk_error": a.raw, "causal_score": np.round(a.score, 4), "alarm": a.alarm.astype(int)})
        st.download_button("Download scores (CSV)", export.to_csv(index=False), file_name=f"{Path(res['name']).stem}_scores.csv", mime="text/csv")
    with frame_tab:
        nav = st.columns([1, 1, 6])
        nav[0].button("‹ Prev", on_click=jump, args=(max(cur - 1, 0),), disabled=cur <= 0)
        nav[1].button("Next ›", on_click=jump, args=(min(cur + 1, n - 1),), disabled=cur >= n - 1)
        frame_i = st.slider("Inspect frame", 0, n - 1, key="frame_i")
        state = "WARMING UP" if not a.armed[frame_i] else ("ALARM" if a.alarm[frame_i] else "monitoring")
        cls = "alarm" if state == "ALARM" else ("ok" if state == "monitoring" else "")
        st.markdown(f'<span class="pill {cls}">{state}</span> &nbsp; frame {frame_i} · {frame_i / a.fps:.2f} s · score {a.score[frame_i]:.2f} (threshold {dep.threshold:.2f})',
                    unsafe_allow_html=True)
        cols = st.columns(4)
        for col, (kind, caption) in zip(cols, KINDS):
            stretch(col.image, render(a, frame_i, kind, res["scale"], size=336), caption=caption)
        st.caption("Heat is squared prediction error on one colour scale for the whole video. It shows where the model was surprised; it is not a ground-truth mask and not a safety alert. "
                   "The box is a heuristic (connected region around the error peak).")


def tab_model(dep):
    m = dep.metrics
    d, eff, op = m["detection"]["tol_0"], m.get("efficiency") or {}, m["eval_cfg"]
    st.subheader(dep.label)
    st.caption(f"Architecture `{dep.cfg.model.name}` · {dep.cfg.data.img_size}px · clips of {dep.clip_len} frames · running on {dep.device.type.upper()}")
    a, b, c, dd = st.columns(4)
    a.metric("Parameters", f"{(eff.get('params') or 0) / 1e6:.2f} M")
    b.metric("Benchmark speed", f"{eff.get('fps') or 0:.0f} FPS")
    c.metric("Latency", f"{eff.get('latency_ms') or 0:.1f} ms")
    dd.metric("Alarm threshold", f"{dep.threshold:.3f}")
    st.markdown("**Frozen operating point** (fitted by `evaluate.py` on normal held-out source video; never fitted to an upload): "
                f"score = mean of top-{op['topk']} patch errors ({op['patch']} px), causal smoothing {op['smooth']} frames, persistence {op['min_consecutive']} frame(s), "
                f"threshold = {op['thr_percentile']}th percentile of normal scores.")
    st.markdown(f"**Measured performance** · Protocol {'A' if m['source'] == m['target'] else 'B'}: trained on `{m['source']}`, tested on `{m['target']}` ({m['n_videos']} videos, single seed)")
    a, b, c, dd, ee = st.columns(5)
    a.metric("Causal AUC (micro)", f"{m['frame_auc_micro_causal']:.3f}")
    b.metric("Causal AUC (macro)", f"{m['frame_auc_macro_causal']:.3f}")
    c.metric("Segments detected", f"{d['n_detected']} / {d['n_segments']}")
    dd.metric("Median delay", f"{d['delay_frames_median']:.0f} frames")
    ee.metric("False alarms", f"{d['n_false_alarms']} ({d['false_alarms_per_hour']:.0f}/h)")
    if d["n_detected"] < d["n_segments"] / 2:
        st.markdown(f'<div class="note neg"><b>Read this honestly:</b> at its fixed, conservative threshold this checkpoint detects fewer than half of the annotated segments '
                    f'({d["n_detected"]} of {d["n_segments"]}). The score ranks frames better than it triggers alarms. Expect misses on subtle anomalies; treat the demo as an illustration of the method, '
                    f'not a certified detector.</div>', unsafe_allow_html=True)


def tab_results():
    p = ROOT / "results" / "experiments.json"
    if not p.is_file():
        st.info("No results found. Run `python scripts/collect_results.py` to build them from the evaluation folders.")
        return
    runs = [r for r in json.loads(p.read_text()) if r["in_report"]]
    st.caption("Built by `scripts/collect_results.py` from the real `metrics.json` of each run. Single seed: differences below about 0.02 AUC are noise. "
               "The copy-last-frame row needs no model; a model that does not beat it learned nothing useful.")
    for title, proto, tgt in (("Protocol A · Ped2", "A", "ped2"), ("Protocol A · ShanghaiTech", "A", "shanghaitech"), ("Protocol B · zero-shot ShanghaiTech to Avenue", "B", "avenue")):
        sel = sorted((r for r in runs if r["protocol"] == proto and r["target"] == tgt), key=lambda r: -r["auc_micro"])
        if not sel:
            continue
        st.markdown(f"**{title}**")
        df = pd.DataFrame([{"Model": r["label"], "AUC micro": r["auc_micro"], "AUC macro": r["auc_macro"], "Detected": f"{r['n_detected']}/{r['n_segments']}",
                            "Delay mean (frames)": r["delay_mean"], "False alarms/h": r["fa_per_hour"], "Params (M)": r["params_m"], "FPS": r["fps"]} for r in sel])
        stretch(st.dataframe, df.style.format({"AUC micro": "{:.3f}", "AUC macro": "{:.3f}", "Delay mean (frames)": "{:.1f}", "False alarms/h": "{:.0f}",
                                               "Params (M)": "{:.2f}", "FPS": "{:.0f}"}, na_rep="n/a"), hide_index=True)
    st.markdown("**Key findings**")
    st.markdown('<div class="note"><b>The skip path is what makes the Transformers learn.</b> Without it, the ViT and dual-branch models reproduce the copy-last-frame baseline exactly. '
                'This deviation from the proposal is disclosed.</div>'
                '<div class="note neg"><b>No architecture clearly wins.</b> The 1.9 M-parameter U-Net matches or beats the larger Transformers on Ped2; on ShanghaiTech all are within noise.</div>'
                '<div class="note neg"><b>Scene-aware normalisation did not help.</b> Per-scene z-scoring left AUC unchanged and detected fewer segments than the global score at every matched false-alarm budget. '
                '</div>', unsafe_allow_html=True)
    figs = sorted((ROOT / "results" / "figures").glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, f in zip(cols, figs[i:i + 2]):
            stretch(col.image, str(f), caption=f.stem.replace("_", " "))


# ------------------------------------------------------------------ main
def main():
    st.set_page_config(page_title="Crowd Anomaly Detection", page_icon="🎥", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    defaults = deployment_defaults()
    st.title("Causal Crowd Anomaly Detection")
    st.caption("Next-frame prediction, causal anomaly scoring, alarm state and prediction-error localisation. Flags unusual regions, never individuals; alerts need human review.")

    with st.sidebar:
        st.header("Deployment settings")
        st.caption("Pre-filled from this repository. Change only after selecting another evaluated model.")
        label = st.text_input("Model label", value=defaults["label"])
        checkpoint = st.text_input("Checkpoint path *", value=defaults["checkpoint"], placeholder="/absolute/path/to/best.ckpt")
        eval_dir = st.text_input("Matching evaluation folder *", value=defaults["eval_dir"], placeholder="/absolute/path/to/results/eval/final_run")
        max_frames = st.number_input("Maximum uploaded frames", min_value=20, max_value=2000, value=defaults["max_frames"], step=10)
        with st.expander("How this demo works"):
            st.markdown("""
The demo never fits a threshold to an uploaded video. It applies the source-dataset normaliser, causal smoothing, threshold and persistence rule saved by `scripts/evaluate.py` for the exact checkpoint.
Early frames show *warming up* because their input history is replicate-padded. Uploaded footage is for demonstration only; it is not a validated benchmark.
Run `scripts/evaluate.py` for any new checkpoint and point the two paths above at it.
            """)
    errors = validate_artifacts(checkpoint, eval_dir)
    if errors:
        st.warning("Demo configuration is pending:\n\n" + "\n".join(f"- {e}" for e in errors))
        st.info("Put the `.ckpt` in `checkpoint/` and its evaluation folder in `evals/`, or fill in the sidebar, then rerun.")
        return
    try:
        dep = load_deployment(checkpoint, eval_dir, label)
    except Exception as exc:
        st.error(f"Could not load the selected deployment artifacts: {exc}")
        return
    st.success(f"Ready: {label} · {dep.cfg.model.name} · {dep.cfg.data.img_size}px · {dep.device.type.upper()} · "
               f"threshold {dep.threshold:.3f} · smooth {dep.eval_cfg['smooth']} · persistence {dep.eval_cfg['min_consecutive']}")
    t1, t2, t3 = st.tabs(["Analyse", "Model", "Results"])
    with t1:
        tab_analyse(dep, max_frames)
    with t2:
        tab_model(dep)
    with t3:
        tab_results()


if __name__ == "__main__":
    main()
