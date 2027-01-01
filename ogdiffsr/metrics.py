"""Full RGB spectral metrics, structural diagnostics and paired confidence intervals."""

import math

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .sat import bands, edges, windows


def spectral(sr, hr):
    if sr.shape != hr.shape or sr.ndim != 3 or sr.shape[-1] != 3:
        raise ValueError("Expected matched HxWx3 RGB arrays")
    a = sr.reshape(-1, 3).astype(np.float64)
    b = hr.reshape(-1, 3).astype(np.float64)
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)
    norm = np.sqrt(dot(a, a) * dot(b, b))
    valid = norm > 0
    means = b.mean(0)
    sam = (
        float(np.degrees(np.arccos(np.clip(dot(a, b)[valid] / norm[valid], -1.0, 1.0))).mean())
        if valid.any()
        else None
    )
    ergas = (
        float(25.0 * np.sqrt(np.mean(np.mean((a - b) ** 2, axis=0) / (means**2))))
        if np.all(means > 0)
        else None
    )
    return sam, ergas, int(norm.size - valid.sum())


def boundary_f1_1px(sr_u8: np.ndarray, hr_u8: np.ndarray) -> float:
    g_sr = cv2.cvtColor(sr_u8, cv2.COLOR_RGB2GRAY)
    g_hr = cv2.cvtColor(hr_u8, cv2.COLOR_RGB2GRAY)
    e_sr = cv2.Canny(g_sr, 60, 150) > 0
    e_hr = cv2.Canny(g_hr, 60, 150) > 0
    if not e_hr.any() and not e_sr.any():
        return 1.0
    if not e_hr.any() or not e_sr.any():
        return 0.0
    k3 = np.ones((3, 3), np.uint8)
    d_hr = cv2.dilate(e_hr.astype(np.uint8), k3, iterations=1) > 0
    d_sr = cv2.dilate(e_sr.astype(np.uint8), k3, iterations=1) > 0
    prec = float((e_sr & d_hr).sum()) / float(e_sr.sum())
    rec = float((e_hr & d_sr).sum()) / float(e_hr.sum())
    return 0.0 if (prec + rec) == 0 else (2.0 * prec * rec / (prec + rec))


@torch.no_grad()
def diagnostics(sr, hr, low):
    def codes(t):
        return (t[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def psnr(mse):
        return -10 * math.log10(max(float(mse), 1e-12))

    edge = edges(low)[0]
    if tuple(8 * n for n in edge.shape) != sr.shape[-2:]:
        raise ValueError("Expected even LR and aligned x4 SR")
    mask = edge.repeat_interleave(8, 0).repeat_interleave(8, 1)
    error = (sr[0] - hr[0]).square().mean(0)
    reproj = (
        F.interpolate(
            sr, size=low.shape[-2:], mode="bicubic", align_corners=False, antialias=True
        )
        - low
    )
    up = F.interpolate(
        low, scale_factor=4.0, mode="bicubic", align_corners=False
    ).clamp(0, 1)
    obs, pred, truth = bands(up), bands(sr), bands(hr)
    cos, rank = [], []
    anti = valid = 0
    for band, k in zip(obs, (4, 4, 4, 2)):
        d = windows(pred[band] - obs[band], k)[0]
        t = windows(truth[band] - obs[band], k)[0]
        s, g, c = d.square().mean(-1), t.square().mean(-1), (d * t).mean(-1)
        active = edge & (g > 1e-5)
        if active.any():
            anti += int((c[active] < 0).sum())
            valid += int(active.sum())
            cos.append(
                float(
                    (c[active] / (s[active] * g[active]).clamp_min(1e-12).sqrt())
                    .clamp(-1, 1)
                    .mean()
                )
            )
        if (~edge).any():
            eps = max(1e-6, 0.1 * float(g.mean()))
            a, b = [torch.log(v[~edge] + eps).sort().values for v in (s, g)]
            rank.append(float((a - b).abs().mean()))
    return {
        "bf1_1px": 100 * boundary_f1_1px(codes(sr), codes(hr)),
        "edge_cos": float(np.mean(cos)) if cos else None,
        "anti_phase_pct": 100 * anti / valid if valid else None,
        "texture_rank": float(np.mean(rank)) if rank else None,
        "edge_psnr": psnr(error[mask].mean()) if mask.any() else None,
        "non_edge_psnr": psnr(error[~mask].mean()) if (~mask).any() else None,
        "mae_lr": float(reproj.abs().mean() * 255),
        "psnr_lr": psnr(reproj.square().mean()),
    }


def _resample(d, clusters):
    # Retain per-image means even when sampling unequal-size parent scenes.
    n = len(d)
    if clusters is not None:
        assert len(clusters) == n
        names, ix = np.unique(clusters, return_inverse=True)
        n = len(names)
        grouped = np.zeros((n, d.shape[1] + 1))
        np.add.at(grouped, ix, np.column_stack([d, np.ones(len(d))]))
        assert grouped[:, -1].sum() == len(d)
        d = grouped
    rng = np.random.default_rng(123)
    if clusters is None:
        samples = np.vstack(
            [
                rng.multinomial(n, np.full(n, 1 / n), size=100).astype(float) @ d / n
                for _ in range(100)
            ]
        )
    else:
        sampled = np.vstack(
            [
                rng.multinomial(n, np.full(n, 1 / n), size=100).astype(float) @ d
                for _ in range(100)
            ]
        )
        samples = sampled[:, :-1] / sampled[:, [-1]]
    return np.percentile(samples, [2.5, 97.5], axis=0)


def paired(rows, reference):
    base = {row["id"]: row for row in reference}
    if (
        len(base) != len(reference)
        or len(rows) != len(base)
        or {r["id"] for r in rows} != base.keys()
    ):
        raise ValueError("Paired comparisons require identical unique IDs")
    groups = {}
    for k in rows[0].keys() & reference[0].keys() - {"id", "excluded_sam"}:
        ids = tuple(
            i
            for i, r in enumerate(rows)
            if r[k] is not None and base[r["id"]][k] is not None
        )
        if ids:
            groups.setdefault(ids, []).append(k)
    results = {}
    for ids, keys in groups.items():
        names = [rows[i]["id"] for i in ids]
        d = np.array(
            [[rows[i][k] - base[rows[i]["id"]][k] for k in keys] for i in ids],
            dtype=np.float64,
        )
        parents = (
            [name.split("__")[0] for name in names]
            if all("__" in n for n in names)
            else None
        )
        lo, hi = _resample(d, parents)
        for j, key in enumerate(keys):
            results[key] = {
                "mean": float(d[:, j].mean()),
                "lower": float(lo[j]),
                "upper": float(hi[j]),
                "n": len(ids),
            }
    return results
