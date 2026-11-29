import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf

from vad.models import build_model
from vad.models.losses import gradient_loss
from vad.utils.schedule import warmup_cosine


class VADLitModule(pl.LightningModule):
    """Training wrapper. L_pred = intensity (MSE) + gradient loss. With model.memory=true the loss becomes
    L = L_pred + l1 * L_recon + l2 * L_mem + l3 * L_compact   (Phase 5; terms exist in training only)."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Plain dict/list/number types only: DictConfig objects inside a checkpoint cannot be
        # loaded by torch>=2.6 with its default weights_only=True.
        cfg_plain = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)
        self.save_hyperparameters({"cfg": cfg_plain})
        self.model = build_model(cfg)

    def forward(self, clip, flow=None):
        # `flow` is optional: models that do not use optical flow simply ignore it.
        return self.model(clip, flow)

    def _step(self, batch, stage):
        # Predict the next frame from the previous frames, then measure how wrong the prediction is.
        pred = self(batch["clip"], batch.get("flow"))
        l_int = F.mse_loss(pred, batch["target"])
        l_grad = gradient_loss(pred, batch["target"])
        # Pixel error keeps colours right; gradient error keeps edges sharp.
        l_pred = l_int + self.cfg.train.gdl_weight * l_grad
        loss = l_pred
        aux = getattr(self.model, "aux", None) or {}
        if stage == "train" and aux:                      # Phase 5 terms (empty unless model.memory=true)
            tc = self.cfg.train
            for key, lam in (("recon", tc.get("lambda_recon", 0.0)), ("mem", tc.get("lambda_mem", 0.0)),
                             ("compact", tc.get("lambda_compact", 0.0))):
                if key in aux:
                    loss = loss + lam * aux[key]
                    self.log(f"train/l_{key}", aux[key].detach(), on_epoch=True, on_step=False)
        # Skill = how far below the trivial "copy the last frame" loss we are (0 = no better, 1 = perfect).
        with torch.no_grad():
            last = batch["clip"][:, -1]
            l_copy = F.mse_loss(last, batch["target"]) + self.cfg.train.gdl_weight * gradient_loss(last, batch["target"])
        on_step = stage == "train"
        self.log(f"{stage}/loss_copy", l_copy, on_epoch=True, on_step=False)
        self.log(f"{stage}/skill", 1.0 - l_pred.detach() / l_copy.clamp_min(1e-8), prog_bar=(stage == "val"), on_epoch=True, on_step=False)
        self.log(f"{stage}/loss", loss, prog_bar=True, on_epoch=True, on_step=on_step)
        self.log(f"{stage}/l_int", l_int, on_epoch=True, on_step=False)
        self.log(f"{stage}/l_grad", l_grad, on_epoch=True, on_step=False)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        tc = self.cfg.train
        opt = torch.optim.AdamW(self.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        # Optional learning-rate schedule: warm up first, then decay along a cosine curve.
        if tc.get("scheduler", "none") != "cosine":
            return opt
        total = int(self.trainer.estimated_stepping_batches)
        warm = int(tc.get("warmup_steps", 300))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: warmup_cosine(step, warm, total))
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}
