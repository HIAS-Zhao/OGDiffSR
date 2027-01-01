"""Training-only Structure-Aware Targets. Inputs are normalized to [-1, 1]."""

import math
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import label

PRIORS = Path(__file__).resolve().parents[1] / "assets" / "sat_priors"


def descriptors(up):
    lr = F.avg_pool2d(up.float().mean(1, keepdim=True), 4, 4)
    b = lr.shape[0]
    p = (
        F.unfold(F.pad(lr, (2, 2, 2, 2), mode="reflect"), 6, stride=2)
        .transpose(1, 2)
        .reshape(b, -1, 6, 6)
    )

    def mean(x):
        return x.mean((-2, -1))

    def rms(x):
        return 0.5 * (mean(x.square()) + 1e-6).log()

    dx = p.diff(dim=-1)[..., :-1, :]
    dy = p.diff(dim=-2)[..., :, :-1]
    center = p[..., 2:4, 2:4]
    return torch.stack(
        (
            rms(p - mean(p)[..., None, None]),
            mean(p),
            rms(dx),
            rms(dy),
            mean(dx * dy) / ((mean(dx.square()) * mean(dy.square())).sqrt() + 1e-6),
            rms(p.diff(n=2, dim=-2)),
            rms(p.diff(n=2, dim=-1)),
            rms(center - mean(center)[..., None, None]),
        ),
        -1,
    )


@lru_cache(maxsize=4)
def codebook(device):
    with np.load(PRIORS / "lr_codebook.npz") as fit:
        return tuple(
            torch.from_numpy(fit[k]).to(device) for k in ("mean", "sd", "centers")
        )


@torch.no_grad()
def group_ids(lr):
    mean, sd, centers = codebook(lr.device)
    with torch.autocast(lr.device.type, enabled=False):
        features = (descriptors(lr) - mean) / sd
        return torch.cdist(features, centers.unsqueeze(0)).argmin(-1)


@lru_cache(maxsize=4)
def lookup(device):
    with np.load(PRIORS / "risk_table.npz") as z:
        return tuple(torch.from_numpy(z[k]).to(device) for k in ("cuts", "protect"))


def protect(up, classes, edge, ids):
    cuts, table = lookup(up.device)
    core = descriptors(up)[..., -1]
    quartile = (core[..., None] > cuts[classes]).sum(-1)
    sizes = torch.stack([torch.bincount(row)[row] for row in ids])
    tier = (sizes > 1).long() + (sizes > 8).long()
    return edge | table[classes, quartile, tier].view_as(edge)


@torch.no_grad()
def edges(native):
    """One decision per 2x2 native LR pixels (=8x8 HR); RGB detects chromatic edges."""
    p = F.pad(native.float(), (1, 1, 1, 1), mode="replicate")
    dx = (p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]) * 0.5
    dy = (p[:, :, 2:, 1:-1] - p[:, :, :-2, 1:-1]) * 0.5

    def neighborhood(x):
        return F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 4, 2)

    xx = neighborhood(dx.square()).mean(1)
    yy = neighborhood(dy.square()).mean(1)
    xy = neighborhood(dx * dy).mean(1)
    trace = xx + yy
    coherence = ((xx - yy).square() + 4 * xy.square()).sqrt() / trace.clamp_min(1e-12)
    polarity = (neighborhood(dx).square() + neighborhood(dy).square()).mean(
        1
    ) / trace.clamp_min(1e-12)
    strength = F.avg_pool2d(dx.square() + dy.square(), 2, 2).mean(1).sqrt()
    return (strength >= 4 / 255) & (coherence >= 0.65) & (polarity >= 0.35)


def components(classes, edge):
    # Labels never connect unlike classes or pass through a marked edge.
    h, w = edge.shape[-2:]
    colors = (classes.view_as(edge) + 1).masked_fill(edge, 0).cpu().numpy()
    labels = np.stack([label(c, background=0, connectivity=1) for c in colors])
    ids = torch.from_numpy(labels).to(edge.device).long().flatten(1)
    unique = torch.arange(h * w, device=edge.device).view(1, -1) + h * w + 1
    return torch.where(edge.flatten(1), unique, ids)


def routing(up, native):
    edge = edges(native)

    classes = group_ids(up)
    regions = components(classes, edge)
    local = protect(up, classes, edge, regions)
    return local, components(classes, local)


@torch.no_grad()
def assigned_energy(s, g, ids):
    def group_order(x):
        order = x.flatten(1).argsort(dim=1, stable=True)
        return order.gather(1, ids.gather(1, order).argsort(dim=1, stable=True))

    sr_order = group_order(s)
    gt_order = group_order(g)
    out = torch.empty_like(g.flatten(1))
    return out.scatter_(1, sr_order, g.flatten(1).gather(1, gt_order)).view_as(g)


def patches(lr):
    p = F.unfold(F.pad(lr, (2, 2, 2, 2), mode="reflect"), 6, stride=2)
    return p.transpose(1, 2).reshape(lr.shape[0], -1, 3, 6, 6)


def features(p):
    def rms(x):
        return 0.5 * (x.square().mean((-3, -2, -1)) + 1.0e-6).log()

    dx = p.diff(dim=-1)[..., :-1, :]
    dy = p.diff(dim=-2)[..., :, :-1]
    a, b, c = [x.mean((-3, -2, -1)) for x in (dx.square(), dy.square(), dx * dy)]
    coherence = ((a - b).square() + 4 * c.square()).sqrt() / (a + b + 1.0e-6)
    flat = p - p.mean((-2, -1), keepdim=True)
    center = p[..., 2:4, 2:4]
    linearity = (dx.mean((-2, -1)).square() + dy.mean((-2, -1)).square()).mean(-1) / (
        a + b + 1.0e-6
    )
    return torch.stack(
        [
            rms(flat),
            rms(dx),
            rms(dy),
            rms(p.diff(n=2, dim=-2)),
            rms(p.diff(n=2, dim=-1)),
            rms(center - center.mean((-2, -1), keepdim=True)),
            coherence,
            linearity,
            rms(dx.diff(dim=-2)),
            rms(flat - flat.mean(-3, keepdim=True)),
            p.mean((-3, -2, -1)),
        ],
        -1,
    )


@lru_cache(maxsize=4)
def load(device):
    with np.load(PRIORS / "predictability_mlp.npz") as data:
        return {k: torch.from_numpy(data[k]).to(device) for k in data}


@torch.no_grad()
def score(lr):
    data = load(lr.device)
    with torch.autocast(lr.device.type, enabled=False):
        x = (features(patches(lr.float())) - data["mean"]) / data["std"]
        h = F.silu(F.linear(x, data["w1"], data["b1"]))
        return F.linear(h, data["w2"], data["b2"]).squeeze(-1)


DIMS = {"lh1": (0, 48), "hl1": (48, 96), "hh1": (96, 144), "hh2": (144, 156)}


@lru_cache(maxsize=4)
def table(device):
    with np.load(PRIORS / "mahalanobis_envelope.npz") as saved:
        return {k: torch.from_numpy(saved[k]).to(device) for k in saved}


@torch.no_grad()
def context(lr, up):
    with torch.autocast(lr.device.type, enabled=False):
        tab = table(lr.device)
        mu = F.linear(patches(lr).flatten(-3), tab["coef"][:-1].T, tab["coef"][-1])
        ids = group_ids(up)
        u = (
            torch.bucketize(score(lr).contiguous(), load(lr.device)["cuts"]).float()
            / 99
        )
        return mu, ids, u.reshape(lr.shape[0], lr.shape[-2] // 2, lr.shape[-1] // 2)


def distances(error, ids, tab, b):
    norm = error.square().sum(-1)
    axes = tab[b + "_axes"][ids]
    projected = (axes * error.unsqueeze(-2)).sum(-1).square()
    tail = (norm - projected.sum(-1)).clamp_min(0)
    return (projected / tab[b + "_eig"][ids]).sum(-1) + tail / tab[b + "_tail"][ids]


def envelope_relief(hf, band, k, ctx, over):
    mu, ids, u = ctx
    with torch.autocast(hf.device.type, enabled=False):
        a, z = DIMS[band]
        tab = table(hf.device)
        y = F.unfold(hf.float(), k, stride=k).transpose(1, 2)
        e = y - mu[..., a:z] - tab[band + "_bias"][ids]
        d = distances(e, ids, tab, band)
        cap = tab[band + "_qell"][ids]
        violation = (d / cap.clamp_min(1.0e-10)).clamp_min(1).log().reshape_as(over)
        relief = u * (over - torch.minimum(over, violation))
        return relief


class Regions:
    def __init__(self, ids, k):
        self.ids = ids
        self.k = k

    def dot(self, x, y):
        # Router IDs lie in [0, 2*H*W]; accumulation is per image and per band.
        a = F.avg_pool2d((x * y).mean(1, keepdim=True), self.k, self.k)
        flat = a.flatten(1)
        accum = flat.new_zeros(flat.shape[0], 2 * flat.shape[1] + 1)
        sums = accum.scatter_add(1, self.ids, flat).gather(1, self.ids).reshape_as(a)
        return F.interpolate(sums, scale_factor=self.k, mode="nearest")


def regional_relief(d, t, relief, k, u, ids):
    (grad,) = torch.autograd.grad(relief.sum(), d, retain_graph=True)
    with torch.no_grad():
        active = F.interpolate(
            (relief > 0)[:, None].float(), scale_factor=k, mode="nearest"
        )
        weight = F.interpolate((0.5 + 0.5 * u)[:, None], scale_factor=k, mode="nearest")
        move = active * weight * grad
        err = active * (d.detach() - t)
        region = Regions(ids, k)
        alpha = region.dot(move, err).clamp_min(0) / region.dot(err, err).clamp_min(
            1.0e-30
        )
        safe = (move - alpha * err) / weight
    proxy = F.avg_pool2d((d - d.detach()) * safe, k, k).sum(1) * (k * k)
    return relief.detach() + proxy


def windows(x, k):
    batch, channels, height, width = x.shape
    return (
        x.reshape(batch, channels, height // k, k, width // k, k)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch, height // k, width // k, channels * k * k)
    )


def image(x, shape, k):
    batch, channels, height, width = shape
    return (
        x.reshape(batch, height // k, width // k, channels, k, k)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(shape)
    )


def dot(a, b):
    return (a * b).sum(dim=-1, keepdim=True)


def normalize(x):
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return x / norm.clamp_min(1e-30), norm


@torch.no_grad()
def steer(gradient, error, perceptual, positional, k):
    g = windows(gradient.float(), k)
    e, e_norm = normalize(windows(error.float(), k))
    p = windows(perceptual.float(), k)
    parallel = dot(g, e) * e
    u, u_norm = normalize(g - parallel)
    v, v_norm = normalize(p - dot(p, e) * e)
    cosine = dot(u, v).clamp(-1, 1)
    tangent, tangent_norm = normalize(v - cosine * u)

    # Maximize agreement with LPIPS within 60 degrees of the original
    # MSE-orthogonal component, retaining >= half of the directional SAT descent.
    best_direction = torch.where(cosine >= 0.5, v, 0.5 * u + math.sqrt(0.75) * tangent)
    g_norm = torch.linalg.vector_norm(g, dim=-1, keepdim=True)
    p_norm = torch.linalg.vector_norm(p, dim=-1, keepdim=True)
    valid = (
        positional[..., None]
        & (e_norm > 0)
        & (u_norm > 1e-5 * g_norm)
        & (v_norm > 1e-5 * p_norm)
        & (tangent_norm > 1e-5)
    )
    result = torch.where(valid, parallel + u_norm * best_direction, g)
    return image(result, gradient.shape, k).to(gradient.dtype)


BAND_WEIGHTS = {"lh1": 0.87, "hl1": 0.83, "hh1": 1.17, "hh2": 1.14}
OVER_LOG_MARGIN = 1e-5


def haar(x):
    a, b, c, d = (
        x[..., ::2, ::2],
        x[..., ::2, 1::2],
        x[..., 1::2, ::2],
        x[..., 1::2, 1::2],
    )
    return (
        (a + b + c + d) * 0.5,
        (-a - b + c + d) * 0.5,
        (-a + b - c + d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def bands(x):
    ll, h, v, d = haar(x)
    return {"lh1": h, "hl1": v, "hh1": d, "hh2": haar(ll)[3]}


def loss_maps(s, g, c):
    g = g.detach()
    q = c.clamp_min(0).square() / (s + 1e-12)
    lower = 0.4 * g
    upper = torch.maximum(q, lower)
    eps = (g.mean((-2, -1), keepdim=True) * 0.1).clamp_min(1e-6)
    under = F.relu(torch.log((lower + eps) / (s + eps)))
    over = F.relu(torch.log((s + eps) / (upper + eps)) - OVER_LOG_MARGIN)
    return under, over, eps


def sat_loss(x_sr, x_gt, x_lr, native_input, perceptual_gradient):
    """Use a detached spatial LPIPS gradient, in the same image coordinates as x_sr."""
    if x_lr.shape[-2:] != tuple(4 * i for i in native_input.shape[-2:]) or any(
        i % 8 for i in x_lr.shape[-2:]
    ):
        raise ValueError("SAT requires even LR dimensions and an aligned 4x image")
    gamma = 0.5
    if x_sr.shape != x_gt.shape or x_sr.shape != x_lr.shape:
        raise ValueError("SAT inputs must align")
    sr = x_sr.float() * 0.5 + 0.5
    gt = x_gt.detach().float() * 0.5 + 0.5
    lr = x_lr.detach().float() * 0.5 + 0.5
    native = native_input.detach().float() * 0.5 + 0.5
    edge, ids = routing(lr, native)
    ctx = context(native, lr)
    ob, tb, bb = bands(sr), bands(gt), bands(lr)
    perceptual = bands(perceptual_gradient.detach().float())
    loss = sr.new_zeros(())
    for band, weight in BAND_WEIGHTS.items():
        d, t = ob[band] - bb[band], tb[band] - bb[band]

        k = 2 if band == "hh2" else 4

        def pool(x, k=k):
            return F.avg_pool2d(x, k, stride=k).mean(1)

        s, g, c = pool(d.square()), pool(t.square()), pool(d * t)
        u0, o0, eps = loss_maps(s, g, c)
        target = assigned_energy(s, g, ids)
        under = torch.where(
            edge, u0, F.relu(torch.log((0.4 * target + eps) / (s + eps)))
        )
        over = torch.where(
            edge, o0, F.relu(torch.log((s + eps) / (target + eps)) - OVER_LOG_MARGIN)
        )
        relief = envelope_relief(d + bb[band], band, k, ctx, over)
        if torch.is_grad_enabled() and d.requires_grad:
            relief = regional_relief(d, t, relief, k, ctx[2], ids)
            d.register_hook(
                partial(
                    steer,
                    error=(d - t).detach(),
                    perceptual=perceptual[band],
                    positional=edge,
                    k=k,
                )
            )
        loss = (
            loss
            + weight * ((0.5 + 0.5 * ctx[2]) * (under + gamma * (over - relief))).mean()
        )
    return loss
