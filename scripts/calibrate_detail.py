"""Estimate the two-pass Frechet derivative and solve the constrained detail kernel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ogdiffsr.data import aid_names, read, save
from ogdiffsr.ogb.calibration import DINO, ETA, local_statistics, project, transport
from ogdiffsr.ogb.model import load_body


def fit(data, weights):
    import pyiqa

    if pyiqa.__version__ != "0.1.16":
        raise RuntimeError("Install pyiqa==0.1.16")

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    net = load_body(weights / "ogdiffsr_ogb_folded.pt").cuda()
    metrics = {
        k: pyiqa.create_metric(
            "lpips-vgg" if k == "lpips" else k,
            device="cuda",
            **({"test_y_channel": False} if k != "lpips" else {}),
        )
        .net.eval()
        .requires_grad_(False)
        for k in ("lpips", "ssim", "psnr")
    }
    dino = metrics["dino"] = DINO().cuda()
    names = aid_names("train")
    if len(set(names)) != 8000:
        raise ValueError("Expected 8000 training pairs")

    def image(folder, name):
        return read(data / folder / name, "cuda")

    x, y = [], []
    with torch.no_grad():
        for name in names:
            original = net(image("lr", name), image("base", name))
            save(original, data / "folded" / name)
            x.append(dino(image("folded", name)).cpu())
            y.append(dino(image("hr", name)).cpu())
    coefficients, report = transport(torch.cat(x).numpy(), torch.cat(y).numpy())
    print(report, flush=True)
    coefficients = torch.from_numpy(coefficients).float().cuda()
    gram = torch.zeros((432, 432), dtype=torch.float64, device="cuda")
    jac = torch.zeros((4, 3, 432), dtype=torch.float64, device="cuda")
    for i, name in enumerate(names):
        with torch.no_grad():
            _, feature = net.features(image("lr", name), image("base", name))
        g, j = local_statistics(
            metrics, image("folded", name), feature, image("hr", name), coefficients[i]
        )
        gram.add_(g)
        jac.add_(j)
        if (i + 1) % 100 == 0:
            print(i + 1, len(names), flush=True)
    return gram.cpu().numpy() / len(names), jac.cpu().numpy() / len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument(
        "--moments", type=Path, help="Re-solve from saved training statistics"
    )
    parser.add_argument("--eta", type=float, default=ETA)
    args = parser.parse_args()
    args.weights.mkdir(parents=True, exist_ok=True)
    if args.moments:
        with np.load(args.moments, allow_pickle=False) as data:
            gram, jac = data["gram"], data["gradients"]
    else:
        gram, jac = fit(args.data / "aid_train", args.weights)
        np.savez(args.weights / "moments.npz", gram=gram, gradients=jac)
    kernel, report = project(gram.astype(np.float64), jac.astype(np.float64), args.eta)
    print(json.dumps(report, indent=2))
    np.savez(args.weights / "ogdiffsr_detail_kernel.npz", weight=kernel, eta=args.eta)


if __name__ == "__main__":
    main()
