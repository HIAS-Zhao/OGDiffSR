"""Unit-relative-RMSE directions with a finite-step bound for the mean negative PSNR."""

import itertools
import math

import numpy as np
import torch
from torch.nn import functional as F

from .model import remove_dc

ETA = 0.04984817


def project(gram, gradients, eta):
    if not (eta > 0 and math.isfinite(eta)):
        raise ValueError("Step size eta must be finite and positive")
    if gram.shape != (432, 432) or gradients.shape != (4, 3, 432):
        raise ValueError("Expected (432, 432) Gram matrix and (4, 3, 432) gradients")
    if not (np.isfinite(gram).all() and np.isfinite(gradients).all()):
        raise ValueError("Non-finite calibration statistics")
    gram = (gram + gram.T) * 0.5
    eig, v = np.linalg.eigh(gram)
    if eig[-1] <= 0:
        raise ArithmeticError("Gram matrix must have positive spectral norm")
    keep = eig > np.finfo(np.float64).eps * len(eig) * eig[-1]
    basis = v[:, keep] / np.sqrt(eig[keep])
    j = (gradients @ basis).reshape(4, -1)
    obj_norm = np.linalg.norm(j[0])
    if obj_norm <= np.finfo(np.float64).eps:
        raise ArithmeticError("Zero DINOv2 objective gradient in whitened subspace")
    target = -j[0] / obj_norm
    rows = j[1:]
    c = 10 / math.log(10.0)
    rhs = np.array([-c * eta, 0.0, 0.0])
    # For an active affine face, maximize the linear objective on its intersection
    # with the unit sphere. The least-norm point and the tangent are orthogonal.
    best = None
    for n in range(4):
        for active in itertools.combinations(range(3), n):
            a = rows[list(active)]
            b = rhs[list(active)]
            offset = np.linalg.lstsq(a, b, rcond=None)[0]
            rad_sq = float(offset @ offset)
            if rad_sq > 1.0 + 1.0e-12 or not np.allclose(
                a @ offset, b, rtol=0, atol=1.0e-11
            ):
                continue
            if rad_sq >= 1.0 - 1.0e-12:
                u = offset / max(1.0, math.sqrt(rad_sq))
            else:
                tangent = target - np.linalg.lstsq(a, a @ target, rcond=None)[0]
                if np.linalg.norm(tangent) <= np.finfo(float).eps:
                    continue
                u = offset + tangent * math.sqrt(
                    max(0.0, 1.0 - rad_sq) / (tangent @ tangent)
                )
            if np.any(rows @ u > rhs + 1.0e-10):
                continue
            value = float(target @ u)
            if best is None or value > best[0]:
                best = value, u, active
    if best is None or best[0] <= 0:
        raise ArithmeticError("No feasible descent at the requested step")
    retained, u, active = best
    w = u.reshape(3, -1) @ basis.T
    if not np.isclose(np.sum((w @ gram) * w), 1.0, rtol=0, atol=1.0e-9):
        raise ArithmeticError("Failed to normalize quadratic metric q(w)=1")

    def audit(weight, tol=1.0e-7):
        mat = weight.astype(np.float64)
        q = float(np.sum((mat @ gram) * mat))
        s = np.einsum("kij,ij->k", gradients, mat)
        upper = float(eta * s[1] + c * eta**2 * q)
        if not (
            s[0] < 0
            and abs(q - 1.0) < 1.0e-5
            and upper <= tol
            and np.max(s[2:]) <= tol
        ):
            raise ArithmeticError("Calibrated kernel violated linearized constraints")
        return {
            "q": q,
            "slopes": dict(
                zip(("dino_fd", "negative_psnr", "negative_ssim", "lpips"), s.tolist())
            ),
            "psnr_loss_upper_db": upper,
        }

    saved = w.astype(np.float32)
    return saved.reshape(3, 48, 3, 3), dict(
        rank=int(keep.sum()),
        dimension=432,
        strength=eta,
        retained_descent=retained,
        active=list(active),
        psnr_rhs=float(rhs[0]),
        **audit(w, tol=1.0e-9),
        fp32=audit(saved, tol=1.0e-6),
    )


def transport(x, y):
    """Average-loss convention. Returned per-image derivatives must be averaged."""
    n, dims = x.shape
    if n <= dims or x.shape != y.shape:
        raise ValueError("Expected matched (N, D) feature matrices with N > D")
    x, y = x.astype(np.float64, copy=True), y.astype(np.float64, copy=True)
    diff = x.mean(0) - y.mean(0)
    x -= x.mean(0)
    y -= y.mean(0)
    a, b = (z.T @ z / (n - 1) for z in (x, y))
    # The derivative map T = A^{-1/2} (A^{1/2} B A^{1/2})^{1/2} A^{-1/2}.
    val, vec = np.linalg.eigh(a)
    if val[-1] <= 0:
        raise ArithmeticError("Degenerate zero-variance feature matrix")
    numerical = np.finfo(float).eps * dims * val[-1]
    active = val > numerical
    val, vec = val[active], vec[:, active]
    root = vec * np.sqrt(val)
    inverse = vec / np.sqrt(val)
    cross = root.T @ b @ root
    eig, u = np.linalg.eigh((cross + cross.T) / 2)
    if eig.min() < -1e-9 * max(1.0, float(eig.max())):
        raise ArithmeticError("Indefinite cross-covariance in Frechet transport")
    sigma = np.sqrt(eig.clip(min=0))
    transform = (inverse @ u * sigma) @ (inverse @ u).T
    scale_ref = max(1.0, float(a.trace() + b.trace()))
    raw_distance = float(diff @ diff + a.trace() + b.trace() - 2 * sigma.sum())
    if raw_distance < -1e-9 * scale_ref:
        raise ArithmeticError("Negative Frechet distance beyond numerical tolerance")
    distance = max(0.0, raw_distance)
    gradient = 2 * diff + 2 * n / (n - 1) * (x - x @ transform)
    if not np.isfinite(gradient).all():
        raise ArithmeticError("Non-finite Frechet gradient")
    denom = max(float(np.linalg.norm(b)), 1.0e-30)
    return gradient, {
        "train_dino_fd": distance,
        "rank": int(active.sum()),
        "dimensions": dims,
        "n": n,
        "covariance_error": float(np.linalg.norm(transform @ a @ transform - b) / denom),
    }


def columns(feature):
    # Linear design for exactly the same 3x3 convolution and 4x4 projection as deployment.
    n, c, h, w = feature.shape
    assert n == 1 and h % 4 == w % 4 == 0
    x = F.unfold(feature, kernel_size=3, padding=1).view(1, 9 * c, h, w)
    return remove_dc(x).view(9 * c, -1)


def local_statistics(net, image, feature, hr, coefficient):
    image = image.detach().requires_grad_()
    features = net["dino"](image)
    losses = [
        (features * coefficient).sum(),
        -net["psnr"](image, hr).sum(),
        -net["ssim"](image, hr).sum(),
        net["lpips"](image, hr).sum(),
    ]
    gradients = [torch.autograd.grad(loss, image)[0].flatten(2)[0] for loss in losses]
    design = columns(feature)
    assert design.dtype == torch.float32 and image.shape[0] == 1
    # Quadratic term in mean relative MSE, the tangent majorant of mean log MSE.
    mse = (image.detach() - hr).square().mean()
    gram = (design @ design.T) / (image.numel() * (mse + 1.0e-8))
    jac = torch.cat(gradients) @ design.T
    return gram, jac.view(4, 3, -1)


class DINO(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from transformers import Dinov2Model

        self.encoder = Dinov2Model.from_pretrained(
            "facebook/dinov2-base",
            revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
            use_safetensors=True,
        )
        self.register_buffer(
            "image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.eval().requires_grad_(False)

    def forward(self, x):
        x = F.interpolate(
            x, size=(224, 224), mode="bicubic", align_corners=False, antialias=True
        ).clamp(0, 1)
        y = self.encoder(
            pixel_values=(x - self.image_mean) / self.image_std
        ).last_hidden_state[:, 0, :]
        assert y.shape == (len(x), 768) and y.dtype == torch.float32
        return y
