"""Memory bank of normal patterns (Phase 5), in the spirit of MemAE (Gong et al., 2019) but over patch tokens.

Every fused token z (one per 16x16 patch) is re-expressed as a sparse convex combination of K learned prototypes:
    w = softmax(cos(z, prototypes) / tau)  ->  hard shrinkage (small weights -> 0)  ->  renormalise
    z_hat = w @ prototypes
The decoder only ever sees z_hat, so it can only draw things the prototypes can express. Prototypes are learned on
normal video only, which should make anomalous content harder to reproduce.

Training-time terms (returned by forward, combined in VADLitModule):
    L_mem      entropy of the addressing weights (small = sparse, few prototypes per token)
    L_compact  pulls each feature to its nearest prototype (and that prototype to the feature)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MemoryBank(nn.Module):
    def __init__(self, dim, slots=256, shrink=2.0, tau=0.1):
        super().__init__()
        self.slots, self.shrink, self.tau = slots, shrink, tau
        self.mem = nn.Parameter(torch.randn(slots, dim) * dim ** -0.5)
        self.keep_weights, self.last_weights = False, None

    def forward(self, z):                                   # z: [B, N, D]
        sim = F.normalize(z, dim=-1) @ F.normalize(self.mem, dim=-1).t()          # [B, N, K] cosine similarity
        sim = sim.float()                                   # keep the addressing maths in fp32 under AMP
        w = (sim / self.tau).softmax(-1)
        if self.shrink > 0:                                 # hard shrinkage: weights below shrink/K are dropped
            thr = self.shrink / self.slots
            w = F.relu(w - thr) * w / ((w - thr).abs() + 1e-12)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
        z_hat = w @ self.mem
        if self.keep_weights:
            self.last_weights = w.detach()
        if not self.training:
            return z_hat, {}
        ent = -(w * torch.log(w + 1e-12)).sum(-1).mean()
        idx = sim.argmax(-1)                                # nearest prototype per token
        near = self.mem[idx]
        compact = F.mse_loss(z, near.detach()) + F.mse_loss(z.detach(), near)
        return z_hat, {"mem": ent, "compact": compact}
