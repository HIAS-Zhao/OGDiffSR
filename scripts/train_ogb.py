"""Train the bypass and auxiliary cell-mean readout on independent crop streams."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from ogdiffsr.data import aid_names, read
from ogdiffsr.ogb.model import OGB


def rate(step, total, peak):
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * step / (total - 1))))


def schedule(seed, n, steps, batch, side, height, width):
    rng = np.random.default_rng(seed)
    indices = np.concatenate(
        [rng.permutation(n) for _ in range(math.ceil(steps * batch / n))]
    )[: steps * batch]
    return np.stack(
        [
            indices.reshape(steps, batch),
            rng.integers(height - side + 1, size=(steps, batch)),
            rng.integers(width - side + 1, size=(steps, batch)),
        ],
        axis=1,
    )


def image_gradients(image: torch.Tensor):
    grad_x = image[:, :, :, 1:] - image[:, :, :, :-1]
    grad_y = image[:, :, 1:, :] - image[:, :, :-1, :]
    return grad_x, grad_y


def haar_bands(image: torch.Tensor):
    a = image[:, :, 0::2, 0::2]
    b = image[:, :, 0::2, 1::2]
    c = image[:, :, 1::2, 0::2]
    d = image[:, :, 1::2, 1::2]
    return (
        (a + b + c + d) * 0.5,
        (-a - b + c + d) * 0.5,
        (-a + b - c + d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def reconstruction_losses(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    lpips_model: torch.nn.Module,
):
    reconstruction = reconstruction.clamp(-1.0, 1.0)
    pixel = torch.sqrt((reconstruction - target).square() + 1e-6).mean()
    perceptual = lpips_model(reconstruction, target).mean()

    rec_x, rec_y = image_gradients(reconstruction)
    tgt_x, tgt_y = image_gradients(target)
    gradient = F.l1_loss(rec_x, tgt_x) + F.l1_loss(rec_y, tgt_y)

    rec_bands = haar_bands(reconstruction)
    tgt_bands = haar_bands(target)
    wavelet = (
        sum(
            F.l1_loss(rec_band, tgt_band)
            for rec_band, tgt_band in zip(rec_bands[1:], tgt_bands[1:])
        )
        / 3.0
    )

    low_frequency = F.l1_loss(F.avg_pool2d(reconstruction, 8), F.avg_pool2d(target, 8))

    return (
        pixel + 2 * perceptual + 0.05 * gradient + 0.05 * wavelet + 0.1 * low_frequency
    )


def crop(root, names, entry, device):
    batches = [[], [], []]
    for idx, y, x in zip(*entry):
        for dest, folder, factor in zip(batches, ("lr", "base", "hr"), (1, 4, 4)):
            with Image.open(root / folder / names[idx]) as im:
                dest.append(
                    np.array(
                        im.crop(
                            (
                                factor * x,
                                factor * y,
                                factor * (x + 32),
                                factor * (y + 32),
                            )
                        )
                    )
                )
    return [
        torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255
        for batch in batches
    ]


@torch.no_grad()
def validate(net, root, device):
    values = []
    for name in aid_names("val"):
        low, base, hr = [read(root / k / name, device) for k in ("lr", "base", "hr")]
        pred = net(low, base).mul(255).round() / 255
        values.append(-10 * torch.log10((pred - hr).square().mean() + 1e-8))
    return torch.stack(values).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--max_train_steps", type=int, default=20000)
    parser.add_argument("--validate_every", type=int, default=1000)
    args = parser.parse_args()
    if args.max_train_steps < 4 or args.validate_every < 1:
        parser.error("Training steps and validation frequency must be positive")
    import lpips

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    args.weights.mkdir(parents=True, exist_ok=True)
    seed = 123
    torch.manual_seed(seed)
    names = aid_names("train")
    steps = args.max_train_steps
    updates = (steps * 3) // 4
    body = schedule(seed, len(names), steps, 8, 32, 150, 150)
    heads = schedule(seed + 1, len(names), updates, 12, 32, 150, 150)
    net = OGB().to(device)
    metric = lpips.LPIPS(net="vgg").to(device).eval().requires_grad_(False)
    kernel = torch.softmax(
        -0.5 * (torch.arange(-4, 5, device=device).float() / 2) ** 2, 0
    )
    kernel = torch.outer(kernel, kernel).expand(3, 1, 9, 9).contiguous()
    opt = torch.optim.AdamW(
        [p for k, p in net.named_parameters() if not k.startswith("head.")],
        lr=0.0002,
        weight_decay=0,
    )
    head_opt = torch.optim.AdamW(net.head.parameters(), lr=0.0007, weight_decay=0)
    best = -float("inf")
    j = 0
    for i in range(steps):
        net.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = rate(i, steps, 0.0002)
        low, base, hr = crop(args.data / "aid_train", names, body[i], device)
        trunk, delta, _ = net.residual(low, base, scale_gradient=True)
        final = net.reconstruct(base, delta)
        target = 2 * hr - 1
        loss = (
            reconstruction_losses(2 * (base + trunk).clamp(0, 1) - 1, target, metric)
            + 2 * metric(2 * final - 1, target).mean()
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(i)
        loss.backward()
        # Both gradients accumulate before either update on paired steps.
        if (i + 1) * updates // steps > j:
            head_opt.param_groups[0]["lr"] = rate(j, updates, 0.0007)
            low, base, hr = crop(args.data / "aid_train", names, heads[j], device)
            _, delta, _ = net.residual(low, base)
            err = (base + delta).clamp(0, 1) - hr
            fidelity = (
                F.conv2d(err[..., 12:-12, 12:-12], kernel, stride=2, groups=3)
                .abs()
                .mean()
            )
            if not torch.isfinite(fidelity):
                raise FloatingPointError(j)
            fidelity.backward()
            head_opt.step()
            j += 1
        opt.step()
        if (i + 1) % args.validate_every == 0 or i + 1 == steps:
            score = validate(net.eval(), args.data / "aid_val", device)
            net.train()
            print(i + 1, j, "AID-Val PSNR", score, flush=True)
            if score > best:
                best = score
                torch.save(net.state_dict(), args.weights / "ogb_best.pt")
    assert j == updates


if __name__ == "__main__":
    main()
