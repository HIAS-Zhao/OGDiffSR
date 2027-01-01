"""Render the AID training and validation pairs with LR tags."""

import argparse
from pathlib import Path

from ogdiffsr.data import aid_names, save
from ogdiffsr.engine.runtime import Pipeline, arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--no_tsd", action="store_true", help="Decode through frozen VAE branch"
    )
    args = parser.parse_args()
    net = Pipeline(args, use_tsd=False if args.no_tsd else None)
    for split in ("train", "val"):
        root = args.data / ("aid_" + split)
        for name in aid_names(split):
            _, base = net.render(root / "lr" / name)
            save(base, root / "base" / name)


if __name__ == "__main__":
    main()
