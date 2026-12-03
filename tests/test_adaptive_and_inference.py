"""Tests for the scene/running normalizers, the inference helpers and the web API."""
from pathlib import Path

import numpy as np
import pytest

from vad.eval.adaptive import RunningNormalizer, SceneNormalizer, scene_of
from vad.inference import Analysis, alarm_segments, anomaly_box, heat_scale, predictor_state_dict, render

ROOT = Path(__file__).resolve().parents[1]


def test_scene_of():
    assert scene_of("01_0014") == "01" and scene_of("Test003") == "all"


def test_scene_normalizer_uses_scene_statistics_and_falls_back():
    rng = np.random.default_rng(0)
    ids = ["01_001", "01_002", "02_001"]
    raws = [rng.normal(1.0, 0.1, 400), rng.normal(1.0, 0.1, 400), rng.normal(5.0, 1.0, 400)]
    sn = SceneNormalizer.fit(ids, raws, warmup=8)
    assert abs(sn.for_video("01_777").mean - 1.0) < 0.05
    assert abs(sn.for_video("02_000").mean - 5.0) < 0.2
    assert sn.for_video("99_000") is sn.global_norm          # unseen scene -> global statistics


def test_running_normalizer_is_causal():
    rng = np.random.default_rng(1)
    x = rng.normal(1, 0.2, 500)
    rn = RunningNormalizer(window=100, lag=30, warmup=8)
    a = rn(x)
    y = x.copy(); y[300:] += 50.0                             # change only the FUTURE of frame 299
    b = rn(y)
    assert np.allclose(a[:300], b[:300])                      # nothing before the change moves
    assert (a[:50] == 0).all() or np.isfinite(a).all()


def test_alarm_segments():
    a = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1], bool)
    assert alarm_segments(a) == [(1, 2), (5, 5), (7, 8)]
    assert alarm_segments(np.zeros(4, bool)) == []


def test_anomaly_box_finds_peak_region_only():
    m = np.zeros((64, 64), np.float32); m[10:20, 30:44] = 1.0; m[50:52, 5:7] = 0.3
    x0, y0, x1, y1 = anomaly_box(m, scale=1.0)
    assert (x0, y0, x1, y1) == (30, 10, 44, 20)
    assert anomaly_box(np.full((8, 8), 0.01, np.float32), scale=1.0) is None


def test_predictor_state_dict_strips_prefix_and_rejects_mixed():
    assert set(predictor_state_dict({"state_dict": {"model.a": 1, "model.b": 2}})) == {"a", "b"}
    with pytest.raises(ValueError):
        predictor_state_dict({"state_dict": {"model.a": 1, "b": 2}})


def test_render_all_kinds_return_jpeg():
    t, s = 3, 32
    an = Analysis(25.0, np.zeros(t), np.zeros(t), np.array([False, True, True]), np.array([True] * 3),
                  np.random.randint(0, 255, (t, s, s, 3), np.uint8), np.random.randint(0, 255, (t, s, s, 3), np.uint8),
                  np.random.rand(t, s, s).astype(np.float16), (s, s))
    scale = heat_scale(an.err, an.armed)
    for kind in ("orig", "pred", "heat", "overlay"):
        assert render(an, 1, kind, scale, size=64)[:2] == b"\xff\xd8"
