"""Optimize the generator, then jointly train the tethered decoder."""

import argparse
import random
from pathlib import Path

import torch

from ogdiffsr.data import aid_names, pair, read
from ogdiffsr.engine.runtime import Pipeline, arguments
from ogdiffsr.loss import objective


@torch.no_grad()
def validate(pipe, root, metric, joint=True):
    pipe.unet.eval()
    pipe.model.eval()
    psnrs, lpipss = [], []
    for name in aid_names("val"):
        _, sr = pipe.render(root / "lr" / name, use_tsd=joint)
        hr = read(root / "hr" / name, "cuda")
        psnrs.append(-10 * torch.log10((sr - hr).square().mean() + 1e-8))
        lpipss.append(metric(sr * 2 - 1, hr * 2 - 1).mean())
    pipe.unet.train()
    pipe.model.train()
    return torch.stack(psnrs).mean().item(), torch.stack(lpipss).mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--max_train_steps", type=int, default=200000)
    parser.add_argument("--warmup_steps_frozen_vae", type=int, default=15000)
    parser.add_argument("--validate_every", type=int, default=5000)
    parser.add_argument("--no_sat", action="store_true", help="Disable SAT loss")
    parser.add_argument("--no_tsd", action="store_true", help="Train frozen-VAE base only")
    args = parser.parse_args()
    if (
        args.max_train_steps < 1
        or args.warmup_steps_frozen_vae < 0
        or (not args.no_tsd and args.warmup_steps_frozen_vae >= args.max_train_steps)
        or args.validate_every < 1
    ):
        parser.error("Provide a valid training and validation schedule")
    import lpips

    random.seed(123)
    torch.manual_seed(123)
    pipe = Pipeline(args, training=True)
    metric = lpips.LPIPS(net="vgg", spatial=True).eval().requires_grad_(False).cuda()
    opt = torch.optim.AdamW(
        pipe.model.parameters(), lr=5e-5, betas=(0.9, 0.999), weight_decay=0.01
    )
    names = aid_names("train")
    rng = random.Random(123)
    args.weights.mkdir(exist_ok=True, parents=True)
    gen_params = list(pipe.model.lora.parameters()) + list(
        pipe.model.refiner.parameters()
    )
    tsd_params = list(pipe.model.tsd.parameters())
    best = float("inf")
    for step in range(1, args.max_train_steps + 1):
        joint = (not args.no_tsd) and (step > args.warmup_steps_frozen_vae)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for j in range(8):
            idx = ((step - 1) * 8 + j) % len(names)
            if idx == 0:
                rng.shuffle(names)
            low, up, hr = [
                t.contiguous() * 2 - 1
                for t in pair(
                    args.data, "train", names[idx], "cuda", flip=random.random() < 0.5
                )
            ]
            outputs = pipe.predict(up, low, hr, joint)
            loss = objective(
                outputs, hr, up, low, metric, step, use_sat=not args.no_sat
            )
            step_loss += float(loss.detach()) / 8.0
            (loss / 8).backward()
        torch.nn.utils.clip_grad_norm_(gen_params, 1.0, error_if_nonfinite=True)
        if joint:
            torch.nn.utils.clip_grad_norm_(tsd_params, 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(step, step_loss, flush=True)
        can_val = joint or args.no_tsd
        if can_val and (step % args.validate_every == 0 or step == args.max_train_steps):
            val_psnr, val_lpips = validate(pipe, args.data / "aid_val", metric, joint=joint)
            print(step, "AID-Val PSNR", val_psnr, "LPIPS", val_lpips, flush=True)
            if val_lpips < best:
                best = val_lpips
                torch.save(
                    {
                        "model": pipe.model.state_dict(),
                        "use_sat": not args.no_sat,
                        "use_tsd": not args.no_tsd,
                    },
                    args.weights / "ogdiffsr_stage1.pt",
                )


if __name__ == "__main__":
    main()
