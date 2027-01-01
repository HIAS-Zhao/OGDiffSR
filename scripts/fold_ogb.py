"""Merge the readout into the LL and observation convolutions (Eq. 12)."""

import argparse
from pathlib import Path

import torch

from ogdiffsr.ogb.model import load_body

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    root = parser.parse_args().weights
    net = load_body(root / "ogb_best.pt", folded=False)
    merged = net.fold()
    x = torch.rand(1, 3, 32, 32)
    s = torch.rand(1, 3, 128, 128)
    torch.testing.assert_close(net(x, s), merged(x, s), atol=2e-6, rtol=1e-5)
    torch.save(merged.state_dict(), root / "ogdiffsr_ogb_folded.pt")
