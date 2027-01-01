"""Prepare the five benchmark conditions from the original image directories."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ogdiffsr.data import entries


def downsample(hr):
    w, h = hr.size
    if w % 4 or h % 4:
        raise ValueError("Image dimensions must be divisible by four")
    return hr.resize((w // 4, h // 4), Image.Resampling.BICUBIC)


def imresize_x4(hr):
    """Symmetric-border FP32 two-pass antialiased bicubic x4 downsampling (MATLAB imresize)."""
    w, h = hr.size
    if w % 4 or h % 4:
        raise ValueError("Image dimensions must be divisible by four")
    arr = np.asarray(hr, dtype=np.float32)
    scale = 0.25
    kw = 16.0

    def cubic(x):
        ax = np.abs(x)
        r = np.zeros_like(ax)
        m1 = ax <= 1.0
        m2 = (ax > 1.0) & (ax < 2.0)
        r[m1] = (1.5 * ax[m1] - 2.5) * ax[m1] ** 2 + 1.0
        r[m2] = ((-0.5 * ax[m2] + 2.5) * ax[m2] - 4.0) * ax[m2] + 2.0
        return r

    def weights(in_len, out_len):
        u = (np.arange(out_len, dtype=np.float64) + 0.5) / scale + 0.5
        left = np.floor(u - kw / 2.0).astype(np.int64)
        idx = left[:, None] + np.arange(int(np.ceil(kw)) + 2, dtype=np.int64)[None, :]
        wgt = scale * cubic(scale * (u[:, None] - idx))
        wgt /= wgt.sum(axis=1, keepdims=True)
        idx0 = np.mod(idx - 1, 2 * in_len)
        idx0 = np.where(idx0 >= in_len, 2 * in_len - 1 - idx0, idx0)
        return idx0, wgt.astype(np.float32)

    iy, wy = weights(h, h // 4)
    ix, wx = weights(w, w // 4)
    tmp = (wy[:, :, None, None] * arr[iy]).sum(axis=1)
    out = (wx[None, :, :, None] * tmp[:, ix]).sum(axis=2)
    return Image.fromarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def degrade(hr, name):
    rgb = np.asarray(
        downsample(hr.filter(ImageFilter.GaussianBlur(radius=1.6))), dtype=np.float32
    )
    rng = np.random.default_rng(int(name))
    noise = rng.standard_normal(rgb.shape) * np.sqrt(1.5**2 + 0.04 * rgb)
    return Image.fromarray(np.clip(np.rint(rgb + noise), 0, 255).astype("uint8"))


def emit(folder, name, hr, lr=None, matlab_bicubic=False):
    default_lr = (imresize_x4(hr) if matlab_bicubic else downsample(hr)) if lr is None else lr
    for kind, im in (("hr", hr), ("lr", default_lr)):
        dest = folder / kind
        dest.mkdir(parents=True, exist_ok=True)
        level = 2 if folder.name == "dior_test" and kind == "lr" else 3
        im.save(dest / (name + ".png"), compress_level=level)


def index(root):
    result = {}
    for path in root.rglob("*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue
        if path.stem in result:
            raise ValueError(f"Duplicate image ID {path.stem}")
        result[path.stem] = path
    return result


def prepare(dataset, src, out):
    if dataset == "loveda":
        files = sorted(src.glob("*/images_png/*.png"))
        if len(files) != 1669 or len({f.stem for f in files}) != 1669:
            raise ValueError("Expected LoveDA Val")
        for path in files:
            with Image.open(path) as im:
                if im.mode != "RGB" or im.size != (1024, 1024):
                    raise ValueError(path)
                emit(out / "loveda_clean", path.stem, im)
                emit(out / "loveda_degraded", path.stem, im, degrade(im, path.stem))
        return
    files = index(src)
    if dataset == "dota":
        scenes = defaultdict(list)
        for name in entries("dota_test"):
            parent, box = name.split("__")
            scenes[parent].append((name, tuple(map(int, box.split("_")))))
        if len(scenes) != 864 or sum(map(len, scenes.values())) != 18308:
            raise ValueError("Invalid tile list")
        for parent, tiles in scenes.items():
            with Image.open(files[parent]) as im:
                if im.mode != "RGB":
                    raise ValueError(parent)
                for name, (x, y, right, bottom) in tiles:
                    if (
                        right > im.width
                        or bottom > im.height
                        or right - x != 512
                        or bottom - y != 512
                    ):
                        raise ValueError(f"Invalid crop {name} in {im.size}")
                    crop = im.crop((x, y, right, bottom))
                    emit(out / "dota", name, crop, matlab_bicubic=True)
        return
    hashes = {}
    for split in (
        ["aid_train", "aid_val", "aid_test"] if dataset == "aid" else ["dior_test"]
    ):
        for item in (
            entries(split) if dataset == "aid" else map(str, range(11726, 23464))
        ):
            stem = Path(item).stem
            path = files[stem]
            digest = hashlib.sha256(path.read_bytes()).digest()
            if hashes.setdefault(digest, split) != split:
                raise ValueError(f"Cross-split duplicate {stem}")
            with Image.open(path) as im:
                size = 600 if dataset == "aid" else 800
                if im.size != (size, size):
                    raise ValueError(path)
                rgb_im = im.convert("RGB")
                emit(out / split, stem, rgb_im, matlab_bicubic=(dataset == "aid"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["aid", "dior", "dota", "loveda"])
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.out)
