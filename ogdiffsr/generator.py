"""SD 2.1 base with rank-eight residual adapters and a one-step latent correction."""

import torch
from torch import nn

from .tsd import TSD


class DenseBlock(nn.Module):
    def __init__(self, in_ch, growth=32):
        super().__init__()
        # A DenseBlock reuses all earlier features by concatenating them along
        # the channel dimension. This is a lightweight way to let later convs
        # access both low-level and deeper features.
        self.conv1 = nn.Conv2d(in_ch, growth, 3, 1, 1)
        self.conv2 = nn.Conv2d(in_ch + growth, growth, 3, 1, 1)
        self.conv3 = nn.Conv2d(in_ch + 2 * growth, growth, 3, 1, 1)
        self.conv4 = nn.Conv2d(in_ch + 3 * growth, growth, 3, 1, 1)
        self.conv5 = nn.Conv2d(in_ch + 4 * growth, in_ch, 3, 1, 1)
        self.act = nn.SiLU()
        # Start the block as a no-op residual branch. At initialization,
        # conv5 outputs zero, so the outer residual path in LRRB is stable.
        nn.init.zeros_(self.conv5.weight)
        if self.conv5.bias is not None:
            nn.init.zeros_(self.conv5.bias)

    def forward(self, x):
        # Shape convention here: x is [B, C, H/8, W/8] in latent space.
        x1 = self.act(self.conv1(x))
        x2 = self.act(self.conv2(torch.cat([x, x1], dim=1)))
        x3 = self.act(self.conv3(torch.cat([x, x1, x2], dim=1)))
        x4 = self.act(self.conv4(torch.cat([x, x1, x2, x3], dim=1)))
        out = self.conv5(torch.cat([x, x1, x2, x3, x4], dim=1))
        return out


class LRRB(nn.Module):
    def __init__(self, in_ch, mid_ch=64, growth=32, res_scale=0.2):
        super().__init__()
        # Input: concat([z_L (4ch), residual (4ch)]) -> 8 channels.
        # z_L is the VAE-encoded low-quality input latent. residual is the
        # UNet-predicted latent residual that should be removed from z_L.
        self.in_conv = nn.Conv2d(in_ch, mid_ch, 1, 1, 0)
        self.db1 = DenseBlock(mid_ch, growth=growth)
        self.db2 = DenseBlock(mid_ch, growth=growth)
        self.db3 = DenseBlock(mid_ch, growth=growth)
        # Output has 4 channels because it is added to the UNet residual.
        self.out_conv = nn.Conv2d(mid_ch, in_ch // 2, 1, 1, 0)
        self.res_scale = res_scale
        # Initialize the final correction to zero, so early training behaves
        # like the plain UNet residual branch until LRRB learns useful changes.
        nn.init.zeros_(self.out_conv.weight)
        if self.out_conv.bias is not None:
            nn.init.zeros_(self.out_conv.bias)

    def forward_features(self, x_cat):
        # x_cat: [B, 8, H/8, W/8] = concat(encoded_control, model_pred)
        f = self.in_conv(x_cat)
        # Each DenseBlock predicts a residual feature update. res_scale keeps
        # those updates small, which helps stabilize training.
        f = f + self.db1(f) * self.res_scale
        f = f + self.db2(f) * self.res_scale
        f = f + self.db3(f) * self.res_scale
        return f

    def project_output(self, feature):
        # delta_r: [B, 4, H/8, W/8], a correction to the UNet residual.
        return self.out_conv(feature)

    def forward(self, x_cat):
        return self.project_output(self.forward_features(x_cat))


class LowRank(nn.Module):
    """The original rank and alpha are both eight, so the update scale is one."""

    def __init__(self, base):
        super().__init__()
        if isinstance(base, nn.Conv2d):
            self.down = nn.Conv2d(
                base.in_channels,
                8,
                base.kernel_size,
                base.stride,
                base.padding,
                bias=False,
            )
            self.up = nn.Conv2d(8, base.out_channels, 1, bias=False)
        else:
            self.down = nn.Linear(base.in_features, 8, bias=False)
            self.up = nn.Linear(8, base.out_features, bias=False)
        nn.init.normal_(self.down.weight, std=1 / 8)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.up(self.down(x))

    def add_residual(self, layer, args, output):
        return (output + self(args[0].to(self.down.weight.dtype))).to(output.dtype)


class StageOne(nn.Module):
    """Only the learned additions and their buffers are serialized."""

    def __init__(self, unet, decoder):
        super().__init__()
        self.lora = nn.ModuleDict()
        for name, layer in unet.named_modules():
            if not isinstance(layer, (nn.Conv2d, nn.Linear)):
                continue
            if not any(
                t in name
                for t in (
                    "to_k",
                    "to_q",
                    "to_v",
                    "to_out.0",
                    "conv",
                    "proj_out",
                    "proj_in",
                    "ff.net.2",
                    "ff.net.0.proj",
                )
            ):
                continue
            adapter = LowRank(layer)
            self.lora[name.replace(".", "__")] = adapter
            layer.register_forward_hook(adapter.add_residual)
        if len(self.lora) != 258:
            raise ValueError("Expected the SD 2.1 base U-Net")
        self.refiner = LRRB(8)
        self.tsd = TSD(decoder)

    def restore(self, unet, z, embedding):
        timestep = torch.ones(1, device=z.device, dtype=torch.long)
        pred = unet(z, timestep, encoder_hidden_states=embedding.float()).sample.to(
            z.dtype
        )
        return z - (pred + self.refiner(torch.cat([z, pred], dim=1)))
