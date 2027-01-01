"""Inference-only BF16 conversions. One process and one immutable model per device."""

import ctypes as ct
import functools
import hashlib
import os
import subprocess
from pathlib import Path

import torch
from torch.nn import functional as F

bf = torch.bfloat16


@torch.no_grad()
def affine_mode():
    # PyTorch CUDA builds can either contract or round the intermediate
    # multiply of the per-channel shift. Distinguish the two using a fixed,
    # nonzero-mean probe. Never infer this from a GPU name or a metric.
    gen = torch.Generator(device="cuda").manual_seed(841)
    x = (
        torch.randn(1, 128, 64, 64, device="cuda", generator=gen)
        .add_(3)
        .bfloat16()
        .float()
    )
    x[:, :, 0, 0] = 0.0
    w = torch.randn(128, device="cuda", generator=gen)
    b = torch.randn(128, device="cuda", generator=gen)
    z, m, rs = torch.native_group_norm(x, w, b, 1, 128, 64 * 64, 32, 1e-6)
    a = rs[0].repeat_interleave(4) * w
    mean = m[0].repeat_interleave(4)
    # Float64 holds a product of two FP32 values exactly. With a zero
    # feature element in every channel, the output is the shift itself.
    shifts = (b - a * mean, (b.double() - a.double() * mean.double()).float())
    hits = [torch.equal(z[0, :, 0, 0], k) for k in shifts]
    if sum(hits) != 1:
        raise RuntimeError(
            "Ambiguous or unsupported GroupNorm arithmetic. Use eager mode."
        )
    return int(hits[1])


@functools.lru_cache(None)
def library():
    src = Path(__file__).resolve().with_suffix(".cu")
    nvcc = os.environ.get("NVCC", "nvcc")
    ver = subprocess.check_output([nvcc, "--version"])
    arch = "".join(map(str, torch.cuda.get_device_capability()))
    mode = affine_mode()
    code = hashlib.sha256(src.read_bytes() + ver + bytes([mode])).hexdigest()[:16]
    folder = Path(torch.hub.get_dir()) / "ogdiffsr"
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / f"norm_silu_{arch}_{code}.so"
    if not dest.exists():
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-O3",
                "-arch=sm_" + arch,
                "-DAFFINE_CONTRACT=" + str(mode),
                "--prec-div=true",
                "--ftz=false",
                "--fmad=true",
                str(src),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(dest)
    lib = ct.CDLL(str(dest))
    lib.norm_silu.argtypes = (
        [ct.c_void_p] * 7 + [ct.c_int] * 2 + [ct.c_float, ct.c_int, ct.c_void_p]
    )
    lib.norm_silu.restype = ct.c_int
    return lib


def validate(x):
    n, c, h, w = x.shape
    assert n == 1 and x.is_cuda and x.dtype == bf and c % 64 == 0 and h * w % 2 == 0
    assert x.numel() < 2**31 - 256 and x.data_ptr() % 4 == 0
    assert torch.cuda.current_device() == x.device.index
    return c, h, w


def activation(x, norm, fp32=False):
    c, h, w = validate(x)
    g = norm.num_groups
    assert (
        g == 32
        and x.is_contiguous()
        and c % g == 0
        and c // g <= 32
        and h * w * (c // g) >= 512
    )
    assert all(
        t.shape == (c,)
        and t.is_contiguous()
        and t.device == x.device
        and t.dtype == torch.float32
        for t in (norm.weight, norm.bias)
    )
    y = (
        torch.empty_like(x, dtype=torch.float32)
        if fp32
        else torch.empty_like(x, memory_format=torch.contiguous_format)
    )
    parts = x.new_empty((g, 16, 3), dtype=torch.float32)
    ab = x.new_empty((c, 2), dtype=torch.float32)
    stats = x.new_empty((g, 2), dtype=torch.float32)
    rc = library().norm_silu(
        *(v.data_ptr() for v in (x, norm.weight, norm.bias, y, parts, ab, stats)),
        c,
        h * w,
        norm.eps,
        int(fp32),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"Fused activation error {rc}")
    return y


class NormSiLU(torch.nn.Module):
    def __init__(self, norm, fp32):
        super().__init__()
        self.norm = norm
        self.fp32 = fp32
        self.compatible = {}

    def forward(self, x):
        if (
            x.is_cuda
            and x.dtype == bf
            and x.ndim == 4
            and x.shape[0] == 1
            and x.shape[1] % 64 == 0
            and x.shape[1] <= 1024
            and self.norm.num_groups == 32
            and x.is_contiguous()
            and x.numel() < 2**31 - 256
            and x.numel() // 32 >= 512
            and x.shape[2] * x.shape[3] % 2 == 0
        ) and self.compatible.get(x.shape, True):
            fused = activation(x, self.norm, self.fp32)
            if x.shape not in self.compatible:
                reference = F.silu(self.norm(x)).to(fused.dtype)
                self.compatible[x.shape] = torch.equal(reference, fused)
            if self.compatible[x.shape]:
                return fused
        return F.silu(self.norm(x))


def fuse(decoder):
    library()
    for block in decoder.up_blocks:
        for res in block.resnets:
            if not isinstance(res.nonlinearity, torch.nn.SiLU):
                raise TypeError("Expected SD SiLU")
            res.norm1 = NormSiLU(res.norm1, False)
            res.norm2 = NormSiLU(res.norm2, False)
            res.nonlinearity = torch.nn.Identity()
    decoder.conv_norm_out = NormSiLU(decoder.conv_norm_out, True)
    decoder.conv_act = torch.nn.Identity()
