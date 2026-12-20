"""
vad_core.py - deployable core for unsupervised video anomaly detection.
Everything here is causal: the score of frame t uses frames <= t only.
"""
import math
import collections

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- models
class FrozenDINO(nn.Module):
    """Frozen DINOv2 ViT returning normalised patch tokens (N_img, h*w, C) from uint8 RGB."""

    def __init__(self, name, img_hw, pretrained=True):
        super().__init__()
        import timm
        self.m = timm.create_model(name, pretrained=pretrained, img_size=tuple(img_hw), num_classes=0)
        self.m.requires_grad_(False)
        self.npt = int(getattr(self.m, "num_prefix_tokens", 1))
        p = self.m.patch_embed.patch_size
        p = p[0] if isinstance(p, (tuple, list)) else p
        self.grid = (img_hw[0] // p, img_hw[1] // p)
        self.dim = int(self.m.num_features)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode=True):  # the backbone is never put in train mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):  # x: uint8 (N,3,H,W) RGB
        x = (x.float() / 255.0 - self.mean) / self.std
        return self.m.forward_features(x)[:, self.npt:]


class Attn(nn.Module):
    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.drop = heads, drop
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, causal=False):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, dropout_p=self.drop if self.training else 0.0,
                                           is_causal=causal)
        return self.proj(o.transpose(1, 2).reshape(B, L, D))


class STBlock(nn.Module):
    """Divided space-time block: causal temporal attention per patch, then spatial attention per frame."""

    def __init__(self, d, heads, drop, mlp_ratio=4):
        super().__init__()
        self.n1, self.ta = nn.LayerNorm(d), Attn(d, heads, drop)
        self.n2, self.sa = nn.LayerNorm(d), Attn(d, heads, drop)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(mlp_ratio * d, d))
        self.dp = nn.Dropout(drop)

    def forward(self, x):  # (B,T,N,D)
        B, T, N, D = x.shape
        t = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
        t = t + self.dp(self.ta(self.n1(t), causal=True))
        s = t.view(B, N, T, D).permute(0, 2, 1, 3).reshape(B * T, N, D)
        s = s + self.dp(self.sa(self.n2(s)))
        s = s + self.dp(self.mlp(self.n3(s)))
        return s.view(B, T, N, D)


class STPredictor(nn.Module):
    """Input: standardised features of frames (B,T,N,C). Output at position t = prediction of frame t+1.
    Causal in time, so any prefix length 1..T is a valid context."""

    def __init__(self, in_dim, grid, T, d=256, depth=4, heads=8, drop=0.1):
        super().__init__()
        N = grid[0] * grid[1]
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos = nn.Parameter(torch.zeros(1, 1, N, d))
        self.tpos = nn.Parameter(torch.zeros(1, T, 1, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.tpos, std=0.02)
        self.blocks = nn.ModuleList([STBlock(d, heads, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, in_dim)
        nn.init.zeros_(self.out.weight)  # start as "copy the last frame" -> stable training
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        T = x.shape[1]
        h = self.inp(x) + self.pos + self.tpos[:, :T]
        for b in self.blocks:
            h = b(h)
        return x + self.out(self.norm(h))


def pred_loss(pred, tgt):
    mse = (pred - tgt).pow(2).mean()
    cos = 1.0 - F.cosine_similarity(pred, tgt, dim=-1).mean()
    return mse + 0.5 * cos


def patch_err(pred, tgt):
    return (pred.float() - tgt.float()).pow(2).mean(-1)


def amp_ctx(device):
    dev = torch.device(device)
    return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda"))


# ----------------------------------------------------------------------------- scoring
def topk_mean(x, frac):
    k = max(1, int(round(frac * x.shape[-1])))
    return x.topk(k, dim=-1).values.mean(-1)


@torch.no_grad()
def knn_dist(f_raw, bank, k=3, chunk=4096):
    """Cosine distance of each row of f_raw (M,C) to its k nearest rows of the L2-normalised bank (K,C)."""
    q = F.normalize(f_raw.float(), dim=-1).to(bank.dtype)
    out = []
    for i in range(0, q.shape[0], chunk):
        sim = q[i:i + chunk] @ bank.T
        out.append((1.0 - sim.topk(min(k, bank.shape[0]), dim=-1).values.float()).mean(-1))
    return torch.cat(out)


@torch.no_grad()
def greedy_coreset(x, n, proj_dim=128, seed=0):
    """Approximate greedy k-centre selection (PatchCore). Returns indices into x."""
    if x.shape[0] <= n:
        return torch.arange(x.shape[0])
    g = torch.Generator().manual_seed(seed)
    P = (torch.randn(x.shape[1], proj_dim, generator=g) / math.sqrt(proj_dim)).to(x.device)
    z = x.float() @ P
    i = int(torch.randint(len(z), (1,), generator=g))
    idx = [i]
    mind = ((z - z[i]) ** 2).sum(-1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        idx.append(i)
        mind = torch.minimum(mind, ((z - z[i]) ** 2).sum(-1))
    return torch.tensor(idx)


@torch.no_grad()
def video_patch_scores(fz, fraw, head, bank, T, step, knn_k, bs=32):
    """Causal per-patch scores for a whole video.
    fz: standardised feats (L,N,C); fraw: raw feats (L,N,C) (same device).
    Returns pred_err (L,N) with NaN where no past frame exists (t < step), app (L,N). float32 CPU."""
    L, N, _ = fz.shape
    dev = fz.device
    pe = torch.full((L, N), float("nan"))
    groups = collections.defaultdict(list)
    for t in range(L):
        k = min(T, t // step)
        if k > 0:
            groups[k].append(t)
    for k, tl in groups.items():
        offs = torch.arange(k, 0, -1, device=dev) * step
        for i in range(0, len(tl), bs):
            tt = torch.tensor(tl[i:i + bs], device=dev)
            ctx = fz[tt[:, None] - offs[None]]  # (b,k,N,C)
            with amp_ctx(dev):
                pred = head(ctx)[:, -1]
            pe[tt.cpu()] = patch_err(pred, fz[tt]).cpu()
    app = knn_dist(fraw.reshape(L * N, -1), bank, knn_k).view(L, N).cpu()
    return pe, app


def frame_scores(pe, app, frac):
    """Frame-level raw scores (top-k patch mean). pe may contain NaN rows."""
    s_pred = torch.full((pe.shape[0],), float("nan"))
    ok = ~torch.isnan(pe[:, 0])
    if ok.any():
        s_pred[ok] = topk_mean(pe[ok], frac)
    return s_pred.numpy(), topk_mean(app, frac).numpy()


def compute_stats(s_pred, s_app, pe_patches, app_patches):
    def ms(a):
        a = np.asarray(a, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(a.mean()), float(a.std() + 1e-8)
    st = {}
    st["pred_m"], st["pred_s"] = ms(s_pred)
    st["app_m"], st["app_s"] = ms(s_app)
    st["ppred_m"], st["ppred_s"] = ms(pe_patches)
    st["papp_m"], st["papp_s"] = ms(app_patches)
    return st


def fuse_frames(s_pred, s_app, st, w):
    zp = np.nan_to_num((np.asarray(s_pred) - st["pred_m"]) / st["pred_s"], nan=0.0)
    za = (np.asarray(s_app) - st["app_m"]) / st["app_s"]
    return w * zp + (1 - w) * za, zp, za


def fuse_patches(pe, app, st, w):
    """Patch-level fused z map(s). pe/app: tensors or arrays (...,N)."""
    pe = np.asarray(pe, dtype=np.float32)
    app = np.asarray(app, dtype=np.float32)
    zp = np.nan_to_num((pe - st["ppred_m"]) / st["ppred_s"], nan=0.0)
    za = (app - st["papp_m"]) / st["papp_s"]
    return w * zp + (1 - w) * za


def causal_ema(x, alpha):
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    acc = x[0] if len(x) else 0.0
    for i, v in enumerate(x):
        acc = v if i == 0 else alpha * v + (1 - alpha) * acc
        y[i] = acc
    return y


def alarm_sequence(score, thr, sustain):
    alarm = np.zeros(len(score), dtype=bool)
    run = 0
    for i, s in enumerate(score):
        run = run + 1 if s > thr else 0
        alarm[i] = run >= sustain
    return alarm


def heatmap_from_patches(zmap_flat, grid, out_hw, blur=True):
    h = np.asarray(zmap_flat, dtype=np.float32).reshape(grid)
    h = cv2.resize(h, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    if blur:
        k = max(3, (min(out_hw) // 20) | 1)
        h = cv2.GaussianBlur(h, (k, k), 0)
    return h


def render_overlay(frame_bgr, heat, score, thr, alarm, vmax=6.0):
    """Overlay a z-score heatmap (positive part only) + score bar on a BGR frame."""
    H, W = frame_bgr.shape[:2]
    h = cv2.resize(heat, (W, H))
    hn = np.clip(h / vmax, 0, 1)
    col = cv2.applyColorMap((hn * 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = (hn[..., None] * 0.6).astype(np.float32)
    out = (frame_bgr.astype(np.float32) * (1 - a) + col.astype(np.float32) * a).astype(np.uint8)
    color = (0, 0, 255) if alarm else (0, 200, 0)
    cv2.rectangle(out, (0, 0), (W - 1, H - 1), color, 6 if alarm else 2)
    cv2.putText(out, f"score {score:+.2f}  thr {thr:.2f}{'  ALARM' if alarm else ''}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- deployment
class StreamingDetector:
    """Frame-by-frame detector. Feed BGR frames (any size) in order with .step(frame)."""

    def __init__(self, pkg, device=None, cam_fps=None, pretrained_backbone=True, backbone=None):
        if isinstance(pkg, str):
            pkg = torch.load(pkg, map_location="cpu", weights_only=False)
        self.pkg = pkg
        self.cfg = cfg = pkg["cfg"]
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.backbone = backbone if backbone is not None else FrozenDINO(
            cfg["backbone"], cfg["img_hw"], pretrained=pretrained_backbone)
        self.backbone = self.backbone.to(self.dev).eval()
        self.grid = tuple(pkg["head_kwargs"]["grid"])
        self.head = STPredictor(**pkg["head_kwargs"]).to(self.dev).eval()
        self.head.load_state_dict(pkg["head_state"])
        self.mu = pkg["chan_mean"].to(self.dev)
        self.sd = pkg["chan_std"].to(self.dev)
        bdt = torch.float16 if self.dev.type == "cuda" else torch.float32
        self.bank = pkg["bank"].to(self.dev, bdt)
        self.stats = dict(pkg["stats"])
        self.thr = float(pkg["threshold"])
        self.T = int(cfg["T"])
        fps = cam_fps or cfg["src_fps"]
        self.step_frames = max(1, int(round(cfg["frame_step"] * fps / cfg["src_fps"])))
        self.reset()

    def reset(self):
        self.buf = collections.deque(maxlen=self.T * self.step_frames)
        self.ema, self.run, self.t = None, 0, 0

    def _prep(self, frame_bgr):
        H, W = self.cfg["img_hw"]
        if frame_bgr.shape[:2] != (H, W):
            frame_bgr = cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return torch.from_numpy(x).permute(2, 0, 1)[None].to(self.dev)

    @torch.no_grad()
    def patch_scores(self, frame_bgr, update=True):
        with amp_ctx(self.dev):
            f = self.backbone(self._prep(frame_bgr))[0]
        f = f.float()
        fz = (f - self.mu) / self.sd
        app = knn_dist(f, self.bank, self.cfg["knn_k"]).cpu()
        k = min(self.T, len(self.buf) // self.step_frames)
        err = None
        # Skip the head forward pass entirely when fuse_w=0 (appearance-only mode).
        # The buffer is still updated so fuse_w can be changed at runtime without a reset.
        if k > 0 and self.cfg.get("fuse_w", 0.5) > 0.0:
            ctx = torch.stack([self.buf[-self.step_frames * i] for i in range(k, 0, -1)])[None]
            with amp_ctx(self.dev):
                pred = self.head(ctx)[0, -1]
            err = patch_err(pred, fz).cpu()
        if update:
            self.buf.append(fz)
        return err, app, f

    @torch.no_grad()
    def step(self, frame_bgr):
        c = self.cfg
        err, app, _ = self.patch_scores(frame_bgr)
        s_pred = float(topk_mean(err, c["topk_frac"])) if err is not None else float("nan")
        s_app = float(topk_mean(app, c["topk_frac"]))
        fused, zp, za = fuse_frames([s_pred], [s_app], self.stats, c["fuse_w"])
        fused = float(fused[0])
        a = c["ema_alpha"]
        self.ema = fused if self.ema is None else a * fused + (1 - a) * self.ema
        self.run = self.run + 1 if self.ema > self.thr else 0
        pe = err.numpy() if err is not None else np.full(app.shape, np.nan, np.float32)
        zmap = fuse_patches(pe, app.numpy(), self.stats, c["fuse_w"])
        self.t += 1
        return {"t": self.t - 1, "score": self.ema, "raw": fused, "z_pred": float(zp[0]),
                "z_app": float(za[0]), "alarm": self.run >= c["sustain"],
                "patch_z": zmap.reshape(self.grid)}

    # ---- per-camera calibration on NORMAL footage of the new camera (no labels needed)
    @torch.no_grad()
    def calibrate(self, frames, extend_bank=True, bank_frac=0.7, bank_patches_per_frame=32,
                  max_bank_add=20000, thr_pct=None):
        """frames: list of consecutive BGR frames of NORMAL activity from the target camera.
        Re-estimates normalisation stats + threshold; optionally adds the camera's own
        normal appearance to the kNN bank (first `bank_frac` of frames; rest held out for stats)."""
        c = self.cfg
        self.reset()
        errs, feats = [], []
        for fr in frames:
            e, _, f = self.patch_scores(fr)
            errs.append(e)
            feats.append(f.half())
        n = len(frames)
        split = int(n * bank_frac) if extend_bank else 0
        if extend_bank and split > 0:
            g = torch.Generator().manual_seed(0)
            N = feats[0].shape[0]
            pool = torch.cat([feats[i][torch.randperm(N, generator=g)[:bank_patches_per_frame]]
                              for i in range(split)])
            sel = greedy_coreset(pool, min(max_bank_add, len(pool)))
            add = F.normalize(pool[sel].float(), dim=-1).to(self.bank.dtype)
            self.bank = torch.cat([self.bank, add])
        hold = list(range(split, n))
        app = [knn_dist(feats[i], self.bank, c["knn_k"]).cpu() for i in hold]
        pe = [errs[i] for i in hold]
        s_pred = [float(topk_mean(e, c["topk_frac"])) if e is not None else np.nan for e in pe]
        s_app = [float(topk_mean(a, c["topk_frac"])) for a in app]
        pe_all = torch.cat([e for e in pe if e is not None]).numpy()
        self.stats = compute_stats(s_pred, s_app, pe_all, torch.cat(app).numpy())
        fused, _, _ = fuse_frames(s_pred, s_app, self.stats, c["fuse_w"])
        sm = causal_ema(fused, c["ema_alpha"])
        self.thr = float(np.percentile(sm, thr_pct or c["thr_pct"]))
        self.reset()
        return {"stats": self.stats, "threshold": self.thr, "bank_size": int(self.bank.shape[0])}

    def adapt(self, frames, steps=300, lr=2e-5, bs=8):
        """Light fine-tune of the predictor head on NORMAL footage of the new camera
        (consecutive BGR frames). Run calibrate() afterwards."""
        self.reset()
        with torch.no_grad():
            fz = torch.stack([self.patch_scores(fr, update=False)[2] for fr in frames])
            fz = ((fz - self.mu) / self.sd).half()
        span = self.T * self.step_frames
        if len(fz) <= span:
            raise ValueError("need more than T*step frames to adapt")
        opt = torch.optim.AdamW(self.head.parameters(), lr=lr, weight_decay=0.01)
        self.head.train()
        offs = torch.arange(0, self.T + 1, device=fz.device) * self.step_frames
        losses = []
        for _ in range(steps):
            st = torch.randint(0, len(fz) - span, (bs,), device=fz.device)
            clip = fz[st[:, None] + offs[None]].float()
            with amp_ctx(self.dev):
                pred = self.head(clip[:, :-1])
            loss = pred_loss(pred.float(), clip[:, 1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach().item())
        self.head.eval()
        self.reset()
        return losses

    def export(self, path):
        pkg = dict(self.pkg)
        pkg.update(head_state={k: v.cpu() for k, v in self.head.state_dict().items()},
                   bank=self.bank.half().cpu(), stats=self.stats, threshold=self.thr)
        torch.save(pkg, path)


def process_video(det, in_path, out_video=None, out_csv=None, max_frames=None):
    """Run a StreamingDetector over a video file; optionally write an overlay MP4 and a CSV of scores."""
    cap = cv2.VideoCapture(in_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or det.cfg["src_fps"]
    writer, rows = None, []
    det.reset()
    while True:
        ok, fr = cap.read()
        if not ok or (max_frames and len(rows) >= max_frames):
            break
        r = det.step(fr)
        rows.append((r["t"], r["score"], r["z_pred"], r["z_app"], int(r["alarm"])))
        if out_video:
            if writer is None:
                writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                         (fr.shape[1], fr.shape[0]))
            heat = heatmap_from_patches(r["patch_z"], det.grid, fr.shape[:2])
            writer.write(render_overlay(fr, heat, r["score"], det.thr, r["alarm"]))
    cap.release()
    if writer is not None:
        writer.release()
    if out_csv:
        with open(out_csv, "w") as f:
            f.write("frame,score,z_pred,z_app,alarm\n")
            for row in rows:
                f.write("%d,%.4f,%.4f,%.4f,%d\n" % row)
    return rows
