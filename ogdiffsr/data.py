"""Flat PNG layout shared by training, inference and evaluation."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

SPLITS = Path(__file__).resolve().parents[1] / "splits"


def entries(name):
    return (SPLITS / (name + ".txt")).read_text().splitlines()


def aid_names(split):
    return [Path(i).stem + ".png" for i in entries("aid_" + split)]


def tensor(im, device):
    return (
        torch.from_numpy(np.array(im.convert("RGB")))
        .to(device)
        .permute(2, 0, 1)[None]
        .float()
        / 255
    )


def read(path, device):
    with Image.open(path) as im:
        return tensor(im, device)


def save(image, path):
    if not torch.isfinite(image).all():
        raise FloatingPointError(f"Non-finite image tensor for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    codes = (image[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0)
    Image.fromarray(codes.cpu().numpy()).save(path)


def pair(root, split, name, device, flip=False):
    from PIL import ImageOps

    folder = root / ("aid_" + split)
    with (
        Image.open(folder / "lr" / name) as low,
        Image.open(folder / "hr" / name) as high,
    ):
        low, high = low.convert("RGB"), high.convert("RGB")
        if low.size != (150, 150) or high.size != (600, 600):
            raise ValueError(name)
        if flip:
            low, high = ImageOps.mirror(low), ImageOps.mirror(high)
        up = low.resize(high.size, Image.Resampling.BICUBIC)
        return tuple(tensor(t, device) for t in (low, up, high))
