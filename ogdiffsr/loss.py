"""Detail-aware spatial weights and dual-branch supervision before color alignment."""

import torch
from torch.nn import functional as F

from .sat import sat_loss
from .tsd import gain_supervision

_KERNEL_CACHE = {}


def get_kernel(name, dtype, device):
    key = f"{name}_{dtype}_{device}"
    if key not in _KERNEL_CACHE:
        if name == "sobel_x":
            kernel = torch.tensor(
                [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=dtype, device=device
            ).view(1, 1, 3, 3)
        elif name == "sobel_y":
            kernel = torch.tensor(
                [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=dtype, device=device
            ).view(1, 1, 3, 3)
        elif name == "laplacian":
            kernel = torch.tensor(
                [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=dtype, device=device
            ).view(1, 1, 3, 3)
        elif name == "box3":
            kernel = torch.ones(1, 1, 3, 3, device=device, dtype=dtype) / 9.0
        else:
            raise ValueError(f"Unknown kernel: {name}")
        _KERNEL_CACHE[key] = kernel
    return _KERNEL_CACHE[key]


def conv3x3_same_replicate(x, weight):
    """
    Helper function for 3x3 convolution with replicate padding
    weight: [out_c, in_c, 3, 3], x: [B, C, H, W]
    """
    x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    weight = weight.to(dtype=x.dtype, device=x.device)
    return F.conv2d(x_pad, weight, padding=0)


def build_D(y):
    """Build detail map D from ground-truth image y.

    D highlights local structure by combining:
    1) Sobel gradient magnitude (edge strength),
    2) absolute Laplacian response (high-frequency components),
    3) local variance (texture/roughness).
    Then it applies robust per-image quantile normalization (5-95%).
    """
    y = y.to(dtype=torch.float32)
    if y.shape[1] == 3:
        y_gray = 0.299 * y[:, 0:1] + 0.587 * y[:, 1:2] + 0.114 * y[:, 2:3]
    else:
        y_gray = y.to(dtype=torch.float32)

    device, dtype = y_gray.device, y_gray.dtype
    sobel_x_kernel = get_kernel("sobel_x", dtype, device)
    sobel_y_kernel = get_kernel("sobel_y", dtype, device)
    laplacian_kernel = get_kernel("laplacian", dtype, device)
    box3_kernel = get_kernel("box3", dtype, device)

    grad_x = conv3x3_same_replicate(y_gray, sobel_x_kernel)
    grad_y = conv3x3_same_replicate(y_gray, sobel_y_kernel)
    grad_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
    lap_response = conv3x3_same_replicate(y_gray, laplacian_kernel).abs()
    local_mean = conv3x3_same_replicate(y_gray, box3_kernel)
    local_var = conv3x3_same_replicate((y_gray - local_mean) ** 2, box3_kernel)

    # Combine edge + high-frequency + local texture
    detail_map = (grad_magnitude + lap_response + local_var) / 3.0

    # Normalize to [0, 1] using percentile clipping
    batch_size = detail_map.shape[0]
    flat_map = detail_map.view(batch_size, -1)
    q05 = torch.quantile(flat_map, 0.05, dim=1, keepdim=True).view(batch_size, 1, 1, 1)
    q95 = torch.quantile(flat_map, 0.95, dim=1, keepdim=True).view(batch_size, 1, 1, 1)
    detail_map = torch.clamp((detail_map - q05) / (q95 - q05 + 1e-6), 0, 1)

    detail_map = conv3x3_same_replicate(detail_map, box3_kernel)
    return detail_map


@torch.no_grad()
def weights(prediction, target, perceptual, ramp):
    detail = build_D(target)
    err = (prediction - target).abs()
    pixel = 0.8 * err.mean(1, keepdim=True) + 0.2 * err.std(1, keepdim=True)
    mixed = 0.5 * pixel + 0.5 * perceptual
    lo, hi = [
        torch.quantile(mixed.flatten(1), q, dim=1).view(-1, 1, 1, 1)
        for q in (0.05, 0.95)
    ]
    raw = detail * ((mixed - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    smooth = conv3x3_same_replicate(raw, get_kernel("box3", raw.dtype, raw.device))
    relative = smooth / (smooth.mean((2, 3), keepdim=True) + 1e-6)
    w = 1 + 0.6 * ramp * 2 * torch.tanh(relative / 2)
    return w / (w.mean((2, 3), keepdim=True) + 1e-8)


def objective(outputs, hr, up, low, metric, step, use_sat=True):
    total = 0.0
    for image in outputs[:2]:
        if image is None:
            continue
        lp = metric(image, hr)
        ramp_daw = max(0.0, min(1.0, (step - 2000) / 1000))
        w = weights(image, hr, lp, ramp_daw)
        perceptual = 2 * (lp * w).mean()
        branch_loss = (w * (image - hr).square()).mean() + perceptual
        if use_sat:
            gradient = torch.autograd.grad(
                perceptual, image, retain_graph=True
            )[0].detach()
            sat = sat_loss(image, hr, up, low, gradient)
            branch_loss = branch_loss + 0.1 * min(1.0, step / 1000) * sat
        total = total + branch_loss
    if outputs[2] is not None:
        total = total + 0.0025 * gain_supervision(outputs[2], hr)
    return total
