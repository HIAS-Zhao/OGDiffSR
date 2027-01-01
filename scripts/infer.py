"""Reconstruct a PNG file or directory with the calibrated model."""

import argparse
from pathlib import Path

from PIL import Image

from ogdiffsr.engine.runtime import Pipeline, arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument(
        "--no_tsd",
        action="store_true",
        help="Decode through frozen VAE branch (Forces --no_ogb unless overridden)",
    )
    parser.add_argument(
        "--no_ogb", action="store_true", help="Output Stage-1 reconstruction only"
    )
    parser.add_argument(
        "--no_detail",
        action="store_true",
        help="Disable zero-mean detail calibration (eta=0)",
    )
    parser.add_argument(
        "--dior",
        action="store_true",
        help="Use original JPEG names for DIOR posterior seeds",
    )
    parser.add_argument(
        "--compare", type=Path, help="Require identical RGB bytes to this output folder"
    )
    args = parser.parse_args()
    if args.compare and args.compare.resolve() == args.out.resolve():
        parser.error("The comparison directory must be separate from the output")
    files = sorted(args.input.glob("*.png")) if args.input.is_dir() else [args.input]
    if not files or args.out.resolve() == files[0].parent.resolve():
        raise ValueError("Use a nonempty input and separate output directory")
    use_ogb = not (args.no_ogb or args.no_tsd)
    net = Pipeline(
        args,
        full=use_ogb,
        fast=args.fast,
        use_detail=not args.no_detail,
        use_tsd=False if args.no_tsd else None,
    )
    for path in files:
        dest = args.out / (path.stem + ".png")
        net.infer(path, dest, args.dior, use_ogb=use_ogb)
        if args.compare:
            with (
                Image.open(dest) as actual,
                Image.open(args.compare / dest.name) as expected,
            ):
                if (
                    actual.size != expected.size
                    or actual.mode != expected.mode
                    or actual.tobytes() != expected.tobytes()
                ):
                    raise ValueError(f"RGB mismatch for {path.name}")
    if args.compare:
        print(f"{len(files)} identical RGB outputs")


if __name__ == "__main__":
    main()
