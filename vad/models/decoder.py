import math

import torch
import torch.nn as nn


def init_head(conv, mode):
    """Output-layer init for residual models. 'zero' starts exactly at 'copy the last frame' (but gives the rest of
    the network no gradient until the head has moved); 'small' starts near it with gradients flowing from step 0."""
    if mode == "zero":
        nn.init.zeros_(conv.weight)
    elif mode == "small":
        nn.init.normal_(conv.weight, std=0.01)
    else:
        raise ValueError("head_init must be 'zero' or 'small'")
    nn.init.zeros_(conv.bias)


def _conv_bn_relu(i, o, stride=1):
    return [nn.Conv2d(i, o, 3, stride=stride, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


def skip_input(clip):
    """Causal full-resolution input for the skip path: the last frame and the change since the frame before it
    (6 channels). Uses only frames before the target."""
    return torch.cat([clip[:, -1], clip[:, -1] - clip[:, -2]], dim=1)


class HiResSkip(nn.Module):
    """Small conv pyramid on the raw pixels. Returns one feature map per decoder stage (coarse -> fine) so fine
    detail does not have to squeeze through the 16x16-pixel token bottleneck (same idea as UNETR / TransUNet)."""

    def __init__(self, in_ch, out_chs):
        super().__init__()
        fine = list(out_chs)[::-1]
        self.stem = nn.Sequential(*_conv_bn_relu(in_ch, fine[0]), *_conv_bn_relu(fine[0], fine[0]))
        self.down = nn.ModuleList(nn.Sequential(*_conv_bn_relu(fine[j - 1], fine[j], stride=2), *_conv_bn_relu(fine[j], fine[j]))
                                  for j in range(1, len(fine)))

    def forward(self, x):
        feats = [self.stem(x)]
        for d in self.down:
            feats.append(d(feats[-1]))
        return feats[::-1]


class TokenDecoder(nn.Module):
    """Token grid [B, N, D] -> pixel tensor [B, 3, H, W] by log2(patch) conv-transpose upsampling stages.
    With skip=True every stage also receives full-resolution conv features computed from the raw pixels
    (`skip_img`, built with skip_input(clip))."""

    def __init__(self, embed_dim, patch, zero_init=True, head_init="zero", skip=False):
        super().__init__()
        stages = int(math.log2(patch))
        assert 2 ** stages == patch, "patch must be a power of two"
        chs = [embed_dim] + [max(16, 128 // 2 ** i) for i in range(stages)]
        self.up = nn.ModuleList(nn.Sequential(nn.ConvTranspose2d(chs[i], chs[i + 1], 2, 2), nn.BatchNorm2d(chs[i + 1]), nn.ReLU(inplace=True))
                                for i in range(stages))
        self.refine = nn.ModuleList(nn.Sequential(*_conv_bn_relu(2 * chs[i + 1] if skip else chs[i + 1], chs[i + 1]))
                                    for i in range(stages))
        self.skip = HiResSkip(6, chs[1:]) if skip else None
        self.out = nn.Conv2d(chs[-1], 3, 1)
        if zero_init:
            init_head(self.out, head_init)

    def forward(self, tokens, grid, skip_img=None):
        b = tokens.shape[0]
        x = tokens.transpose(1, 2).reshape(b, -1, grid, grid)
        feats = self.skip(skip_img) if self.skip is not None else [None] * len(self.up)
        for up, refine, f in zip(self.up, self.refine, feats):
            x = up(x)
            x = refine(x if f is None else torch.cat([x, f], dim=1))
        return self.out(x)
