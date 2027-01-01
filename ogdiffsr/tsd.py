"""Tethered Spectral Decoder and integer-grid edge refinement."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

BANDS = 5

MIX = 0.65

RANK = 24


def spectrum(x):
    frame = F.pad(x.float(), (12,) * 4, mode="reflect")
    centered = frame - frame.mean((-2, -1), keepdim=True)
    spec = torch.fft.rfft2(centered)
    h, w = frame.shape[-2:]
    ys = torch.fft.fftfreq(h, device=x.device)[:, None]
    xs = torch.fft.rfftfreq(w, device=x.device)[None, :]
    labels = torch.bucketize(
        (xs.square() + ys.square()).sqrt(),
        x.new_tensor([0.055, 0.12, 0.22, 0.35], dtype=torch.float32),
    )
    freq_weight = torch.full_like(labels, 2, dtype=torch.float32)
    freq_weight[:, 0] = 1
    if w % 2 == 0:
        freq_weight[:, -1] = 1
    freq_weight[0, 0] = 0
    bank = torch.stack([freq_weight * (labels == i) for i in range(BANDS)]).flatten(1)
    bank = bank / bank.sum(1, keepdim=True)
    power = spec.abs().square().flatten(-2) @ bank.T
    return spec, labels, power


def keys(lr, x, basis):
    lr = lr.float()
    l = lr[..., ::2, ::2]
    # Preserve the calibrated 24-channel FFT batch and GEMM shape. Only the
    # first RGB phase enters the descriptor. Repetition avoids extra filters.
    observed = (
        spectrum(l.repeat(1, 8, 1, 1))[2].clamp_min(1.0e-7).log().flatten(1) * 0.5
    )
    hidden = (
        spectrum(F.conv2d(x.float(), basis[:, :, None, None]))[2]
        .clamp_min(1.0e-10)
        .sqrt()
        .log()
        .flatten(1)
    )
    quant = (
        torch.quantile(
            lr.flatten(2),
            torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=lr.device),
            dim=2,
        )
        .permute(1, 0, 2)
        .flatten(1)
    )
    common = torch.cat((quant, observed[:, : 3 * BANDS]), 1)
    return torch.cat((common, hidden), 1)


def apply_gain(h, spec, labels, log):
    log = F.pad(log.reshape(h.shape[0], h.shape[1], BANDS - 2), (2, 0))
    gains = MIX * (log.exp().clamp(0.5, 2.0) - 1)
    move = torch.fft.irfft2(
        spec * gains[..., labels], s=(h.shape[-2] + 24, h.shape[-1] + 24)
    )[..., 12:-12, 12:-12]
    move = move - move.mean((-2, -1), keepdim=True)
    return (h.float() + move).to(h.dtype)


def split_features(x):
    def smooth(v, k):
        return F.avg_pool2d(F.pad(v, (k // 2,) * 4, mode="replicate"), k, 1)

    fine = smooth(x, 3)
    broad = smooth(x, 9)
    return broad, fine - broad, x - fine


def visible_basis(dec):
    weight = dec.conv_out.weight.detach().float().cpu()
    vectors = weight.permute(1, 0, 2, 3).reshape(weight.shape[1], -1)
    q = torch.linalg.qr(vectors, mode="reduced").Q.T.contiguous()
    folded = torch.einsum("ochw,kc->okhw", weight, q).contiguous()
    assert (weight - torch.einsum("okhw,kc->ochw", folded, q)).abs().max() < 1e-5
    return q, folded


def blur(x, size):
    return F.avg_pool2d(F.pad(x, (size // 2,) * 4, mode="replicate"), size, 1)


def coords(dec):
    weight = (
        dec.up_blocks[0]
        .resnets[0]
        .conv1.weight.detach()
        .cpu()
        .float()
        .transpose(0, 1)
        .flatten(1)
    )
    v = torch.linalg.eigh(weight @ weight.T).eigenvectors[:, -RANK:].T.contiguous()
    return v * v[torch.arange(RANK), v.abs().argmax(1)].sign()[:, None]


class BandFusion(nn.Module):
    def __init__(self, basis, folded):
        super().__init__()
        self.register_buffer("basis", basis)
        self.register_buffer("folded", folded)

        width = len(basis)
        self.gates = nn.Sequential(
            nn.Conv2d(3 + 4 * width, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 3, 1),
        )
        nn.init.zeros_(self.gates[-1].weight)
        nn.init.zeros_(self.gates[-1].bias)
        self.register_buffer("start", torch.tensor([0.90, 0.60, 0.18]).view(1, 3, 1, 1))

    def forward(self, native, delta, raw, lr):
        coarse = blur(delta, 9)
        middle = blur(delta, 3)
        desc = torch.cat(
            [
                F.avg_pool2d(t, 4)
                for t in (native, delta, abs(delta - middle), abs(middle - coarse))
            ]
            + [2 * lr - 1],
            1,
        )
        gates = self.start + 1.10 * self.gates(desc).tanh()
        a, b, c = F.interpolate(
            gates, size=delta.shape[-2:], mode="bilinear", align_corners=False
        ).chunk(3, 1)
        update = a * coarse + b * (middle - coarse) + c * (delta - middle)
        return (raw + F.conv2d(update, self.folded, padding=1)).clamp(-1, 1)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        groups = min(16, channels)
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class LRConditionEncoder(nn.Module):
    """Encode native-resolution LR into LR, 2x LR, and 4x LR features."""

    def __init__(self, base_channels: int = 64, num_blocks: int = 4):
        super().__init__()
        if base_channels % 16 != 0:
            raise ValueError("base_channels must be divisible by 16")

        self.stem = nn.Conv2d(3, base_channels, 3, padding=1)
        self.native_blocks = nn.Sequential(
            *[ResidualBlock(base_channels) for _ in range(num_blocks)]
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(base_channels),
        )
        high_channels = base_channels // 2
        self.up4 = nn.Sequential(
            nn.Conv2d(base_channels, high_channels, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(high_channels),
        )

    def forward(self, lr: torch.Tensor) -> list[torch.Tensor]:
        native = self.native_blocks(self.stem(lr))
        x2 = F.interpolate(
            native, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        x2 = self.up2(x2)
        x4 = F.interpolate(x2, scale_factor=2.0, mode="bilinear", align_corners=False)
        x4 = self.up4(x4)
        # The SD decoder has four up blocks.  Its final two blocks both output
        # at full image resolution, so they share the x4 condition feature.
        return [native, x2, x4, x4]


class LRConditionedDecoderAdapter(nn.Module):
    decoder_channels = (512, 512, 256, 128)

    def __init__(self, condition_channels: int = 64, condition_blocks: int = 4):
        super().__init__()
        self.condition_encoder = LRConditionEncoder(
            base_channels=condition_channels,
            num_blocks=condition_blocks,
        )
        input_channels = (
            condition_channels,
            condition_channels,
            condition_channels // 2,
            condition_channels // 2,
        )
        self.zero_convs = nn.ModuleList(
            [
                nn.Conv2d(in_ch, out_ch, 1)
                for in_ch, out_ch in zip(input_channels, self.decoder_channels)
            ]
        )
        for layer in self.zero_convs:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)


def _blur(image):
    kernel = image.new_tensor([1, 6, 15, 20, 15, 6, 1]).div(64)
    channels = image.size(1)
    horizontal = kernel.reshape(1, 1, 1, 7).expand(channels, 1, 1, 7)
    vertical = kernel.reshape(1, 1, 7, 1).expand(channels, 1, 7, 1)
    mode = "reflect" if min(image.shape[-2:]) > 3 else "replicate"
    blurred = F.conv2d(
        F.pad(image, (3, 3, 0, 0), mode=mode), horizontal, groups=channels
    )
    return F.conv2d(F.pad(blurred, (0, 0, 3, 3), mode=mode), vertical, groups=channels)


def _luma(rgb):
    return 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def anchored_readout(raw, proposal, lr_zero_to_one):
    """Inputs raw and proposal are RGB in [-1, 1]; returns LR-anchored guided RGB in [-1, 1]."""
    with torch.autocast(device_type=raw.device.type, enabled=False):
        stock = raw.float().clamp(-1, 1)
        reference = stock.view_as(stock)
        delta = proposal.float().clamp(-1, 1) - reference
        # Eight 8-bit levels before a two-pass binomial low pass. The convolution
        # attenuates period-four variations along either axis while allowing color/structure updates.
        coarse_cap = 16 / 255
        coarse = _blur(coarse_cap * torch.tanh(delta / coarse_cap))
        stock_luma = _luma(reference)
        edge = stock_luma - _blur(stock_luma)
        requested_detail = _luma(delta - coarse)
        # Local least-squares gain on the frozen-branch detail. It reinforces consistent
        # edges without inverting polarity or introducing detail on flat regions.
        denominator = _blur(edge.square()) + (8 / 255) ** 2
        gain = (_blur(requested_detail * edge) / denominator).clamp(0, 0.25)
        lr_luma = _luma(lr_zero_to_one.float())
        contrast = F.max_pool2d(lr_luma, 3, 1, 1) + F.max_pool2d(-lr_luma, 3, 1, 1)
        evidence = ((contrast - 4 / 255) / (12 / 255)).clamp(0, 1)
        evidence = F.interpolate(
            evidence, size=stock.shape[-2:], mode="bilinear", align_corners=False
        )
        detail_cap = 6 / 255
        fine = detail_cap * torch.tanh(evidence * gain * edge / detail_cap)
        return (stock + coarse + fine).clamp(-1, 1)


MAX_GAIN = 0.25
GAIN_SCALE = 32.0


def cells(x):
    return F.avg_pool2d(x, 4, 4)


def _lift(x):
    return x.repeat_interleave(4, -2).repeat_interleave(4, -1)


def _balanced_detail(edge, evidence, gain, base):
    """Preserve channel gamut, frozen-branch edge polarity, and float mean in each 4x4 cell."""
    cap = 6 / 255
    unit = edge * evidence
    request = cap * torch.tanh(unit * _lift(gain) / cap)
    lo = -1 - base.amin(1, keepdim=True)
    hi = 1 - base.amax(1, keepdim=True)
    value = request.clamp(min=lo, max=hi)
    positive, negative = cells(value.clamp_min(0)), cells((-value).clamp_min(0))
    # At zero gain, both masses vanish. Their positive one-sided derivatives
    # give the correct limiting ratios and a nonzero gradient for the gain head.
    pos_unit = cells((unit * (hi > 0)).clamp_min(0))
    neg_unit = cells((-unit * (lo < 0)).clamp_min(0))
    p = torch.where(positive + negative > 1e-12, positive, pos_unit)
    n = torch.where(positive + negative > 1e-12, negative, neg_unit)
    mass = torch.minimum(p, n)
    scales = torch.where(
        unit >= 0, _lift(mass / p.clamp_min(1e-12)), _lift(mass / n.clamp_min(1e-12))
    )
    return value * scales


class IntegerGain(nn.Module):
    def __init__(self):
        super().__init__()
        # An intercept and three local, bounded predictors; all start at exact zero.
        self.coefficients = nn.Parameter(torch.zeros(4))

    def forward(self, base, lr):
        with torch.autocast(device_type=base.device.type, enabled=False):
            stock = base.float().clamp(-1, 1)
            luma = _luma(stock)
            edge = luma - _blur(luma)
            with torch.no_grad():
                low = _luma(lr.float())
                spread = F.max_pool2d(low, 3, 1, 1) + F.max_pool2d(-low, 3, 1, 1)
                lr_conf = ((spread - 4 / 255) / (12 / 255)).clamp(0, 1)
                support = F.interpolate(
                    lr_conf, size=edge.shape[-2:], mode="bilinear", align_corners=False
                )
                power = cells(edge.detach().square())
                edge_conf = power / (power + (12 / 255) ** 2)
                mismatch = (cells(0.5 + 0.5 * luma.detach()) - low).abs()
                consistency = 1 / (1 + mismatch / (12 / 255))
                features = torch.cat(
                    (
                        torch.ones_like(low),
                        2 * lr_conf - 1,
                        2 * edge_conf - 1,
                        2 * consistency - 1,
                    ),
                    1,
                )
            raw_gain = GAIN_SCALE * (
                features * self.coefficients[None, :, None, None]
            ).sum(1, keepdim=True)
            signed_gain = MAX_GAIN * torch.tanh(raw_gain / MAX_GAIN)
            gain = signed_gain.clamp_min(0)
            fine = _balanced_detail(edge, support, gain, base)
            image, _ = apply_integer_delta(base, fine)
            return image, (signed_gain, edge.detach(), cells(support))


def pil_codes(rgb):
    # torchvision.transforms.functional.to_pil_image floors the float32 [0,1]
    # tensor * 255. Preserve that operation order, including its last-bit effects.
    return ((rgb.float().clamp(-1, 1) * 0.5 + 0.5) * 255).floor()


def apply_integer_delta(base, continuous):
    """Actual hard delta on the PIL grid; use the continuous response only in backward."""
    base = base.float()
    with torch.no_grad():
        old = pil_codes(base)
        lower = -old.amin(1, keepdim=True)
        upper = 255 - old.amax(1, keepdim=True)
        step = torch.round(continuous.detach() * 127.5).clamp(min=lower, max=upper)
        new = old + step
        # Keep the old sub-code phase when possible. A half-code fallback
        # handles a code boundary rounded below the desired integer.
        shifted = (base.detach() + step / 127.5).clamp(-1, 1)
        midpoint = ((new + 0.5) * (2 / 255) - 1).clamp(-1, 1)
        hard = torch.where(pil_codes(shifted) == new, shifted, midpoint)
        hard = torch.where(step == 0, base.detach(), hard)
    soft = base + continuous
    return hard + (soft - soft.detach()), step


def gain_supervision(trace, target):
    """A stronger target for consistent edges, estimated over neighborhoods of three LR cells."""
    signed, stock_edge, support = trace
    with torch.no_grad(), torch.autocast(device_type=target.device.type, enabled=False):
        y = _luma(target.detach().float())
        hr_edge = y - _blur(y)

        def neighborhood(x):
            return F.avg_pool2d(x, 12, 4, 4, count_include_pad=False)

        stock_energy = neighborhood(stock_edge.square())
        hr_energy = neighborhood(hr_edge.square())
        numerator = neighborhood(stock_edge * hr_edge)
        coherence = numerator / (stock_energy * hr_energy).clamp_min(1e-12).sqrt()
        agreement = ((coherence + 0.05) / 0.60).clamp(0, 1)
        ratio = ((hr_energy + 1e-6) / (stock_energy + 1e-6)).sqrt()
        opportunity = ((ratio - 0.75) / 0.65).clamp(0, 1)
        desired = agreement * (0.12 + 0.03 * opportunity)
        mass = support * stock_energy / (stock_energy + (8 / 255) ** 2)
        total = mass.sum().clamp_min(1)
    error = F.smooth_l1_loss(signed / 0.1, desired / 0.1, beta=0.4, reduction="none")
    loss = (mass * error).sum() / total

    return loss


class _ScaleBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, scale):
        ctx.scale = scale
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return gradient * ctx.scale, None


def scale_backward(value, scale):
    return _ScaleBackward.apply(value, scale)


def project(x, matrix):
    return F.conv2d(x, matrix[:, :, None, None])


def stage(fn, *args):
    return (
        checkpoint(fn, *args, use_reentrant=False)
        if torch.is_grad_enabled()
        else fn(*args)
    )


class Guide(nn.Module):
    def __init__(self):
        super().__init__()
        self.pyramid = LRConditionedDecoderAdapter(64, 4)
        self.register_buffer("band_gains", torch.ones(4, 3))
        self.register_buffer(
            "read",
            torch.linalg.qr(
                torch.randn(128, 16, generator=torch.Generator().manual_seed(1729))
            ).Q.T.contiguous(),
        )
        self.cell_basis = nn.Parameter(torch.randn(2048, 32) * 0.0125)
        self.cell_encoder = nn.Sequential(
            nn.Conv2d(259, 72, 1),
            nn.SiLU(),
            nn.Conv2d(72, 72, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(72, 32, 3, padding=1),
        )
        self.condition_projection = nn.Conv2d(64, 8, 1)
        self.condition_to_hidden = nn.Conv2d(8, 72, 3, padding=1)
        for head in (self.cell_encoder[-1], self.condition_to_hidden):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def update(self, h, lr, cond):
        x = torch.cat((F.pixel_unshuffle(project(h, self.read), 4), 2 * lr - 1), 1)
        y = self.cell_encoder[0](x) + self.condition_to_hidden(
            self.condition_projection(cond)
        )
        return F.pixel_shuffle(project(self.cell_encoder[1:](y), self.cell_basis), 4)


class TSD(nn.Module):
    def __init__(self, dec):
        super().__init__()
        self.guide = Guide()
        self.edge_gain = IntegerGain()
        self.gate = BandFusion(*visible_basis(dec))
        self.register_buffer("key_basis", coords(dec))
        self.register_buffer("mu", torch.zeros(150))
        self.register_buffer("sd", torch.ones(150))
        self.projection = nn.Parameter(
            torch.linalg.qr(torch.randn(150, 32)).Q.contiguous()
        )
        self.beta = nn.Parameter(torch.zeros(32, 1536))
        self.center = nn.Parameter(torch.zeros(1536))
        self.register_buffer("lo", torch.full((1536,), -math.log(2)))
        self.register_buffer("hi", torch.full((1536,), math.log(2)))

    def spectral(self, h, lr):
        with torch.autocast("cuda", enabled=False):
            condition = keys(lr, h, self.key_basis)
            encoded = ((condition - self.mu) / self.sd).clamp(-5, 5) @ self.projection
            log = (self.center + encoded @ self.beta).clamp(self.lo, self.hi)
            freq, labels, _ = spectrum(h)
            return apply_gain(h, freq, labels, log)

    def inject(self, i, h, condition):
        if condition.shape[-2:] != h.shape[-2:]:
            condition = F.interpolate(
                condition, h.shape[-2:], mode="bilinear", align_corners=False
            )
        delta = self.guide.pyramid.zero_convs[i](condition).float()
        pieces = split_features(delta)
        gains = self.guide.band_gains[i]
        return (h + sum(gains[k] * v for k, v in enumerate(pieces))).to(h.dtype)

    def forward(self, vae, latent, lr_native):
        lr = (lr_native.float() + 1) * 0.5
        dec = vae.decoder
        latent = scale_backward(latent, 1 / 64)

        def middle(z):
            h = dec.conv_in(vae.post_quant_conv(z.to(vae.post_quant_conv.weight.dtype)))
            return dec.mid_block(h, None)

        h = stage(middle, latent).to(next(dec.up_blocks.parameters()).dtype)
        # Only the separate guided path passes through the learned spectrum modification.
        # Keep the guided references as separate views to preserve FP32
        # gradient accumulation order at the three shared activations.
        guided_h = stage(self.spectral, h.view_as(h), lr).to(h.dtype)
        conditions = stage(self.guide.pyramid.condition_encoder, 2 * lr - 1)
        native = stage(lambda t: dec.up_blocks[0](t, None), h)
        guided = stage(lambda t: dec.up_blocks[0](t, None), guided_h)
        guided = stage(lambda t, c: self.inject(0, t, c), guided, conditions[0])
        for i in range(1, len(dec.up_blocks)):
            block = dec.up_blocks[i]
            native = stage(lambda t, b=block: b(t, None), native)

            def guided_block(t, c, b=block, index=i):
                return self.inject(index, b(t, None), c)

            guided = stage(guided_block, guided, conditions[i])

        def finish(n, g, l, c):
            n = dec.conv_act(dec.conv_norm_out(n))
            g = dec.conv_act(dec.conv_norm_out(g))
            raw = dec.conv_out(n).float()
            with torch.autocast("cuda", enabled=False):
                n = project(n.float().view_as(n), self.gate.basis)
                g = g.float() + self.guide.update(g.float(), l, c.float())
                delta = project(g, self.gate.basis) - n
                proposal = self.gate(n, delta, raw.view_as(raw), l)
                ref = raw.clamp(-1, 1)
                difference = proposal - ref
                numerical = torch.where(
                    difference.abs() < 1 / 4096, difference.detach(), 0.0
                )
                hidden = anchored_readout(raw, ref + (difference - numerical), l)
                return ref, hidden

        stock, base = stage(finish, native, guided, lr, conditions[0])

        final, trace = self.edge_gain(base, lr)
        # Cancel the shared tether only for the native supervision path.
        return scale_backward(stock, 64.0), final, trace
