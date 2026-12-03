"""Tests for the Colab experiment helpers and the seed aggregator."""
import json
from pathlib import Path

import pytest

from scripts.aggregate_seeds import load_runs, summarize
from scripts.experiment_runner import Runner, validate_overrides


def _metrics(run, auc, source="ped2", target="ped2"):
    d = dict(n_segments=12, n_detected=11, delay_frames_mean=30.0, false_alarms_per_hour=100.0)
    return dict(ckpt=f"/content/drive/x/checkpoints/{run}/epoch=1.ckpt" if run != "copy_last" else "copy_last", source=source, target=target,
                frame_auc_micro_causal=auc, frame_auc_macro_causal=auc, frame_auc_micro_pervideo_norm=auc,
                detection={"tol_0": d}, efficiency={"params": 1_000_000, "fps": 100.0})


def _write(tmp_path, items):
    for name, m in items:
        (tmp_path / name).mkdir()
        (tmp_path / name / "metrics.json").write_text(json.dumps(m))


def test_validate_overrides_catches_typos():
    assert validate_overrides("model.fusion=concat train.lambda_recon=0 seed=3 data.flow_mode=none") == []
    assert validate_overrides("model.fusoin=concat") == ["model.fusoin=concat"]
    assert validate_overrides("novalue") == ["novalue"]


def test_runner_skips_finished_runs_and_rejects_bad_keys(tmp_path, capsys):
    r = Runner(tmp_path, dry_run=True)
    r.ensure("a_s1", "ped2", "model.name=unet seed=1", 2)
    assert "train.py" in capsys.readouterr().out
    (r.eval_dir("a_s1", "ped2")).mkdir(parents=True)
    (r.eval_dir("a_s1", "ped2") / "metrics.json").write_text("{}")
    r.ensure("a_s1", "ped2", "model.name=unet seed=1", 2)
    assert "[skip]" in capsys.readouterr().out
    with pytest.raises(ValueError):
        r.ensure("b", "ped2", "model.nope=1", 2)


def test_aggregate_groups_seeds_maps_legacy_and_flags_copy_ties(tmp_path):
    _write(tmp_path, [("copy", _metrics("copy_last", 0.867)),
                      ("u42", _metrics("ped2_unet_lr1e3_sa", 0.906)), ("u1", _metrics("ped2_unet_s1", 0.900)), ("u2", _metrics("ped2_unet_s2", 0.910)),
                      ("t1", _metrics("ped2_vit_noskip_x_s1", 0.8671)), ("t2", _metrics("ped2_vit_noskip_x_s2", 0.8669)),
                      ("w1", _metrics("ped2_bad_s1", 0.80)), ("w2", _metrics("ped2_bad_s2", 0.81))])
    s = summarize(load_runs(tmp_path)).set_index("group")
    assert s.loc["ped2_unet", "n_seeds"] == 3 and abs(s.loc["ped2_unet", "auc_mean"] - 0.9053) < 1e-3
    assert s.loc["ped2_unet", "beats_copy_last"] == "yes"
    assert s.loc["ped2_vit_noskip_x", "beats_copy_last"] == "tie"
    assert s.loc["ped2_bad", "beats_copy_last"] == "no"
