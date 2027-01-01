"""Full-image RGB evaluation and optional paired bootstrap (SR minus reference)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ogdiffsr.data import aid_names, entries, read
from ogdiffsr.metrics import diagnostics, paired, spectral


def setup(device):
    import pyiqa

    if pyiqa.__version__ != "0.1.16":
        raise RuntimeError("Install pyiqa==0.1.16")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    return {
        k: pyiqa.create_metric(
            "lpips-vgg" if k == "lpips" else k,
            device=device,
            **({"test_y_channel": False} if k in ("ssim", "psnr") else {}),
        )
        for k in ("psnr", "ssim", "lpips", "dists", "niqe", "musiq", "fid")
    }


def rgb(path):
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError(f"Expected 8-bit RGB in {path}")
        return np.array(im)


def summarize(rows, niqe_ids=None):
    result = {}
    for k in rows[0]:
        if k in ("id", "excluded_sam"):
            continue
        vals = [
            r[k]
            for r in rows
            if r[k] is not None and (k != "niqe" or niqe_ids is None or r["id"] in niqe_ids)
        ]
        result[k] = math.fsum(vals) / len(vals) if vals else None
    return result


@torch.inference_mode()
def evaluate(args):
    from pyiqa.archs.fid_arch import scandir_images

    hr = args.data / "hr"
    ids = sorted(p.stem for p in hr.glob("*.png"))
    if not ids:
        raise ValueError("Empty HR directory")
    if args.data.name == "aid_test" and set(ids) != {
        Path(i).stem for i in aid_names("test")
    }:
        raise ValueError("Incomplete AID test split")
    if args.data.name == "dota" and set(ids) != set(entries("dota_test")):
        raise ValueError("Incomplete DOTA test split")
    if args.data.name == "dior_test" and set(ids) != set(map(str, range(11726, 23464))):
        raise ValueError("Incomplete DIOR test split")
    for root in (hr, args.sr):
        if sorted(Path(p).name for p in scandir_images(str(root))) != [
            name + ".png" for name in sorted(ids, key=lambda n: n + ".png")
        ]:
            raise ValueError(f"FID folder mismatch at {root}")
    love = args.data.name in ("loveda_clean", "loveda_degraded")
    if love and len(ids) != 1669:
        raise ValueError("Incomplete LoveDA split")
    models = setup(args.device)
    fid = models.pop("fid")
    rows = []
    for start in range(0, len(ids), 2):
        batch = ids[start : start + 2]
        x, y = [[rgb(root / (n + ".png")) for n in batch] for root in (args.sr, hr)]
        X, Y = [
            torch.from_numpy(np.stack(t))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(args.device)
            .float()
            / 255
            for t in (x, y)
        ]
        results = {}
        for k, model in models.items():
            res = model(X) if k in ("niqe", "musiq") else model(X, Y)
            results[k] = res.flatten().tolist()
            if len(results[k]) != len(batch):
                raise ValueError(k)
        for i, name in enumerate(batch):
            sam, ergas, count = spectral(x[i], y[i])
            record = {"id": name, "sam": sam, "ergas": ergas, "excluded_sam": count}
            for k, val in results.items():
                value = val[i]
                if k == "niqe" and not math.isfinite(value):
                    value = None
                elif not math.isfinite(value):
                    raise ValueError((name, k))
                record[k] = value
            if args.diagnostics:
                low = read(args.data / "lr" / (name + ".png"), args.device)
                record.update(diagnostics(X[i : i + 1], Y[i : i + 1], low))
            rows.append(record)
    niqe_ids = (
        set(entries("loveda_niqe_valid"))
        if (love and not getattr(args, "all_niqe", False))
        else None
    )
    result = summarize(rows, niqe_ids=niqe_ids)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "per_image.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False)
    )
    result["fid"] = float(
        fid(
            str(args.sr.resolve()), str(hr.resolve()), verbose=False, batch_size=12
        ).item()
    )
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Prepared split directory"
    )
    parser.add_argument("--sr", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument(
        "--paired", type=Path, help="Reference per_image.json from the same split"
    )
    parser.add_argument(
        "--all_niqe",
        action="store_true",
        help="Average LoveDA NIQE over all method-finite images instead of the 1,643 common-valid subset",
    )
    args = parser.parse_args()
    rows, scores = evaluate(args)
    niqe_pool = (
        set(entries("loveda_niqe_valid"))
        if (
            args.data.name in ("loveda_clean", "loveda_degraded")
            and not args.all_niqe
        )
        else None
    )
    summary = {
        "count": len(rows),
        "niqe_n": sum(
            r["niqe"] is not None and (niqe_pool is None or r["id"] in niqe_pool)
            for r in rows
        ),
        "scores": scores,
    }
    if args.paired:
        summary["paired_ci95"] = paired(rows, json.loads(args.paired.read_bytes()))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "scores.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
