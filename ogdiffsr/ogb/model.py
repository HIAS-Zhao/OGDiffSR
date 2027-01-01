"""Observation-guided subpixel bypass, Eqs. (11)-(13) and (S9)-(S10)."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, 1, 1), nn.SiLU(), nn.Conv2d(ch, ch, 3, 1, 1)
        )

    def forward(self, x):
        return x + self.body(x)


def haar_idwt(sub: torch.Tensor, ll: torch.Tensor) -> torch.Tensor:
    """One-level orthonormal Haar synthesis. sub: (B,9,H,W) = [h,v,d] x3ch."""
    b, _, h, w = sub.shape
    s_h, s_v, s_d = sub[:, 0:3], sub[:, 3:6], sub[:, 6:9]
    x00 = (ll + s_h + s_v + s_d) / 2
    x01 = (ll + s_h - s_v - s_d) / 2
    x10 = (ll - s_h + s_v - s_d) / 2
    x11 = (ll - s_h - s_v + s_d) / 2
    out = sub.new_zeros(b, 3, h * 2, w * 2)
    out[:, :, 0::2, 0::2] = x00
    out[:, :, 0::2, 1::2] = x01
    out[:, :, 1::2, 0::2] = x10
    out[:, :, 1::2, 1::2] = x11
    return out


def box(x, size):
    half = size // 2
    return F.avg_pool2d(F.pad(x, (half,) * 4, mode="replicate"), size, 1)


def response(rgb, delta, theta, curve):
    scale = 14 / 9
    w = theta.tanh()
    broad = box(delta, 5)
    x = rgb + (1.0 - w) * broad + (1.0 + w) * (delta - broad)
    d = x - box(x, 3)
    small, large, multiplier = curve.exp().unbind()
    limit = multiplier * scale / 255.0
    return x + (small - large) * limit * (d / limit).tanh() + (large - 1.0) * d


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = nn.Conv2d(48, 3, 3, padding=1)
        self.obs = nn.Conv2d(48, 3, 3, padding=1, bias=False)
        for p in self.parameters():
            nn.init.zeros_(p)

    def forward(self, feat, obs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=feat.is_cuda):
            return (self.feat(feat) + self.obs(obs)).float()


def remove_dc(x):
    mean = F.avg_pool2d(x, kernel_size=4, stride=4)
    return x - F.interpolate(mean, scale_factor=4, mode="nearest")


class OGB(nn.Module):
    def __init__(self, folded=False):
        super().__init__()
        self.stem = nn.Conv2d(3, 48, 3, padding=1)
        self.body = nn.Sequential(*(ResBlock(48) for _ in range(5)))
        self.head2 = nn.Conv2d(48, 12, 3, padding=1)
        self.base_stem = nn.Conv2d(3, 48, 3, 2, 1)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(96, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
        )
        ch0 = 48
        self.base_stem2 = nn.Sequential(  # 4x -> 2x -> 1x LR downsampling stem
            nn.Conv2d(3, ch0, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(ch0, ch0, 3, 2, 1),
            nn.SiLU(),
            nn.Conv2d(ch0, ch0, 3, 1, 1),
        )
        self.body_mid_fuse = nn.Conv2d(2 * ch0, ch0, 1)
        # HR synthesis head fusing upsampled trunk features, decoded s, and bicubic LR u
        self.level0_head = nn.Sequential(
            nn.Conv2d(ch0 + 6, 48, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, 1, 1, groups=48),
            nn.Conv2d(48, 48, 1),
            nn.SiLU(),
            nn.Conv2d(48, 3, 3, 1, 1),
        )

        self.observation = nn.Conv2d(48, 3, 3, padding=1, bias=False)
        for layer in (self.observation, self.head2, self.level0_head[-1]):
            for param in layer.parameters():
                nn.init.zeros_(param)
        self.head = None if folded else Readout()
        self.theta = nn.Parameter(torch.zeros(()))
        self.curve = nn.Parameter(torch.zeros(3))

    def residual(self, low, base, scale_gradient=False):
        if base.shape != (*low.shape[:2], 4 * low.shape[2], 4 * low.shape[3]):
            raise ValueError("Expected aligned x4 base and LR")
        v = self
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=low.is_cuda):
            feat = v.body_mid_fuse(
                torch.cat([v.body(v.stem(low)), v.base_stem2(base)], 1)
            )
            obs = F.pixel_unshuffle(base, 4) - low.repeat_interleave(16, 1)
            fine = torch.cat([v.up[0](feat), v.base_stem(base)], 1)
            for layer in list(v.up)[1:]:
                fine = layer(fine)
            hr = F.interpolate(
                fine, size=base.shape[-2:], mode="bilinear", align_corners=False
            )
            guide = F.interpolate(
                low, size=base.shape[-2:], mode="bicubic", align_corners=False
            ).clamp(0, 1)
            h = torch.cat([hr, base, guide], 1)
            for i in range(len(v.level0_head) - 1):
                h = v.level0_head[i](h)
            high = v.level0_head[-1](h)
            observation = self.observation(obs)
            bands = v.head2(feat)
            mid = haar_idwt(bands[:, 3:], bands[:, :3] + 4 * observation)
            residual = high.float() + 0.5 * F.interpolate(
                mid.float(), scale_factor=2, mode="nearest"
            )

        delta = residual
        if self.head is not None:
            cell = self.head(feat, obs)
            if scale_gradient:
                cell = cell.detach() + (cell - cell.detach()) / 16
            delta = delta + F.interpolate(cell, scale_factor=4, mode="nearest")
        return residual, delta, h.float()

    def reconstruct(self, base, delta):
        return response(base, delta, self.theta, self.curve).clamp(0, 1)

    def features(self, low, base):
        _, delta, h = self.residual(low, base)
        return self.reconstruct(base, delta), h

    def forward(self, low, base):
        return self.features(low, base)[0]

    @torch.no_grad()
    def fold(self):
        if self.head is None:
            raise ValueError("Already folded")
        merged = deepcopy(self)
        merged.head2.weight[:3].add_(self.head.feat.weight, alpha=4)
        merged.head2.bias[:3].add_(self.head.feat.bias, alpha=4)
        merged.observation.weight.add_(self.head.obs.weight)
        merged.head = None
        return merged


def load_body(path, folded=True):
    model = OGB(folded)
    model.load_state_dict(
        torch.load(path, weights_only=True, map_location="cpu"), strict=True
    )
    return model.eval().requires_grad_(False)


class CalibratedOGB(nn.Module):
    def __init__(self, weights, use_detail=True):
        super().__init__()
        self.model = load_body(Path(weights) / "ogdiffsr_ogb_folded.pt")
        if not use_detail:
            self.eta = 0.0
            self.register_buffer("kernel", torch.zeros(3, 48, 3, 3))
            return
        with np.load(
            Path(weights) / "ogdiffsr_detail_kernel.npz", allow_pickle=False
        ) as f:
            kernel = torch.from_numpy(f["weight"])
            self.eta = float(f["eta"])
        if (
            kernel.shape != (3, 48, 3, 3)
            or kernel.dtype != torch.float32
            or not torch.isfinite(kernel).all()
            or not 0 < self.eta < float("inf")
        ):
            raise ValueError("Invalid detail calibration")
        self.register_buffer("kernel", kernel)

    def components(self, low, base):
        if self.eta == 0.0:
            original = self.model(low, base)
            return original, torch.zeros_like(original)
        original, h = self.model.features(low, base)
        detail = remove_dc(F.conv2d(h, self.kernel, padding=1))
        return original, self.eta * detail

    def forward(self, low, base):
        if self.eta == 0.0:
            return self.model(low, base)
        original, detail = self.components(low, base)
        return (original + detail).clamp(0, 1)
