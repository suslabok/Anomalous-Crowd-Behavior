"""Run-and-evaluate helper for the Colab notebook (importable, unit-tested with dry_run=True).

``Runner.ensure`` trains a run (resuming after a Colab disconnect), evaluates it with scripts/evaluate.py, then frees Drive space.
It is idempotent: when ``<results>/eval/<run>_<dataset>_to_<dataset>/metrics.json`` exists the run is skipped, so after any
disconnect the notebook can simply be re-run from the top.
Every override is checked against configs/default.yaml first, because train.py would silently accept a mistyped key.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
_MISSING = object()


def validate_overrides(overrides: str, config: Path = REPO / "configs" / "default.yaml") -> list[str]:
    """Return the list of override keys that do not exist in the config (empty list = all fine)."""
    cfg = OmegaConf.load(config)
    bad = []
    for tok in shlex.split(overrides):
        key = tok.split("=", 1)[0]
        if "=" not in tok or OmegaConf.select(cfg, key, default=_MISSING) is _MISSING:
            bad.append(tok)
    return bad


class Runner:
    def __init__(self, drive_root="/content/drive/MyDrive/vad_project", repo=REPO, dry_run=False):
        self.drive, self.repo, self.dry = Path(drive_root), Path(repo), dry_run
        self.extra = f"paths.drive_root={self.drive}"      # keeps a quick-test run in its own Drive folder
        self.ckpt_root, self.eval_root, self.log_root = self.drive / "checkpoints", self.drive / "results" / "eval", self.drive / "logs"

    def eval_dir(self, run: str, source: str, target: str | None = None) -> Path:
        return self.eval_root / f"{run}_{source}_to_{target or source}"

    def done(self, run: str, dataset: str) -> bool:
        return (self.eval_dir(run, dataset) / "metrics.json").is_file()

    def _sh(self, cmd: str, log_name: str) -> None:
        print("$", cmd)
        if self.dry:
            return
        self.log_root.mkdir(parents=True, exist_ok=True)
        log = self.log_root / f"{log_name}.txt"
        with open(log, "a") as f:
            f.write(f"\n$ {cmd}\n")
            f.flush()
            p = subprocess.run(cmd, shell=True, cwd=self.repo, stdout=f, stderr=subprocess.STDOUT)
        tail = log.read_text().splitlines()[-12:]
        if p.returncode != 0:
            raise RuntimeError(f"command failed ({p.returncode}); last lines of {log}:\n" + "\n".join(tail))
        print("   ...", "\n   ".join(l[-150:] for l in tail[-4:]))

    def ensure(self, run: str, dataset: str, overrides: str, epochs: int, keep_ckpt: bool = False,
               extra_targets: tuple = ()) -> Path:
        """Train ``run`` on ``dataset`` and evaluate it (Protocol A, plus zero-shot Protocol B for ``extra_targets``)."""
        bad = validate_overrides(overrides)
        if bad:
            raise ValueError(f"unknown config keys in overrides {bad}")
        if self.done(run, dataset):
            print(f"[skip] {run}: evaluation already on Drive")
            return self.eval_dir(run, dataset)
        t0 = time.time()
        self._sh(f"python train.py data.dataset={dataset} {overrides} train.max_epochs={epochs} run_name={run} {self.extra}", run)
        self._sh(f"python scripts/evaluate.py --ckpt {self.ckpt_root / run} --dataset {dataset} {self.extra}", run)
        for tgt in extra_targets:
            self._sh(f"python scripts/evaluate.py --ckpt {self.ckpt_root / run} --dataset {tgt} {self.extra}", run)
        if not self.dry:
            # Free Drive space. last.ckpt is only needed to resume; the best checkpoint only for the demo app.
            (self.ckpt_root / run / "last.ckpt").unlink(missing_ok=True)
            if not keep_ckpt:
                shutil.rmtree(self.ckpt_root / run, ignore_errors=True)
        print(f"[done] {run} in {(time.time() - t0) / 60:.1f} min")
        return self.eval_dir(run, dataset)
