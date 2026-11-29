import torch
import torch.nn as nn

from vad.models.decoder import TokenDecoder, skip_input
from vad.models.vit import SpatialBranch


class SpatialPredictor(nn.Module):
    """Spatial-branch-only next-frame predictor (Phase 3 ablation / stepping stone).

    The most recent `spatial_frames` frames are stacked in the patch embedding (early fusion over time), a ViT
    models patch interactions, and a conv decoder upsamples the token grid back to pixels. With residual=True the
    network predicts a CHANGE relative to the last input frame; its output layer starts at zero / near zero, so
    training starts from the 'copy the last frame' predictor. With skip=True the decoder also gets full-resolution
    conv features of the last frame and the latest frame difference (Phase 4c fix for the token bottleneck)."""

    def __init__(self, img_size=224, patch=16, clip_len=8, spatial_frames=8, embed_dim=256, depth=6, heads=8,
                 mlp_ratio=4.0, residual=True, head_init="zero", skip=False):
        super().__init__()
        self.k, self.residual, self.use_skip = min(spatial_frames, clip_len), residual, skip
        self.branch = SpatialBranch(img_size, patch, self.k, embed_dim, depth, heads, mlp_ratio)
        self.head = TokenDecoder(embed_dim, patch, zero_init=residual, head_init=head_init, skip=skip)

    def forward(self, clip, flow=None):               # clip: B,T,C,H,W ; flow unused
        b, t, c, h, w = clip.shape
        tokens = self.branch(clip[:, -self.k:].reshape(b, self.k * c, h, w))      # B,N,D
        y = self.head(tokens, self.branch.grid, skip_input(clip) if self.use_skip else None)
        return clip[:, -1] + y if self.residual else torch.sigmoid(y)
