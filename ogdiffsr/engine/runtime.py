"""Single-image deployment. Keep byte conversion boundaries explicit."""

import random
import warnings
import zlib
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F

from ..data import save, tensor
from ..generator import StageOne
from ..ogb.model import CalibratedOGB


def align(prediction, source, fast):
    # The reductions in the reference pipeline are CPU FP32. CUDA reductions
    # can change a byte at truncation thresholds. Apply the resulting LUT on GPU.
    def codes(t):
        return ((t.float().clamp(-1, 1) * 0.5 + 0.5) * 255).byte().contiguous()

    def stats(t):
        v = t.cpu().float().div(255).flatten(2)
        return v.mean(2, keepdim=True), (v.var(2, keepdim=True) + 1e-5).sqrt()

    content = codes(prediction)
    cm, cs = stats(content)
    sm, ss = stats(codes(source))
    values = (
        torch.arange(256).float().view(1, 1, -1)
        if fast
        else content.cpu().float().flatten(2)
    )
    adjusted = (
        (((values / 255 - cm) / cs * ss + sm).clamp(0, 1) * 255)
        .byte()
        .to(content.device)
    )
    if fast:
        adjusted = adjusted.gather(2, content.flatten(2).long())
    return (
        adjusted.view_as(content).contiguous(memory_format=torch.channels_last).float()
        / 255
    )


class Graph:
    """Reuse one static OGB graph for a sequence of equally sized inputs."""

    def __init__(self, model):
        self.model = model
        self.graph = None
        self.disabled = False

    def __call__(self, x, base):
        if self.disabled:
            return self.model(x, base)
        if self.graph is None or x.shape != self.x.shape:
            self.x, self.base = x.clone(), base.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.model(self.x, self.base)
            torch.cuda.current_stream().wait_stream(stream)
            try:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.out = self.model(self.x, self.base)
            except RuntimeError as exc:
                self.disabled = True
                warnings.warn(f"Graph capture failed, using eager OGB. {exc}")
                return self.model(x, base)
        self.x.copy_(x)
        self.base.copy_(base)
        self.graph.replay()
        return self.out.clone()


def arguments(parser):
    parser.add_argument("--sd", required=True, help="SD 2.1 base directory or model ID")
    parser.add_argument("--ram", required=True, type=Path, help="RAM Swin-L checkpoint")
    parser.add_argument("--weights", type=Path, default=Path("weights"))


class Pipeline:
    def __init__(
        self,
        args,
        training=False,
        full=False,
        fast=False,
        use_detail=True,
        use_tsd=None,
    ):
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from ram.models.ram import ram
        from transformers import CLIPTextModel, CLIPTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "A BF16-capable CUDA GPU is required for the diffusion pipeline"
            )
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(1)
        self.fast = fast
        torch.manual_seed(123)
        self.tokenizer = CLIPTokenizer.from_pretrained(args.sd, subfolder="tokenizer")
        self.text = (
            CLIPTextModel.from_pretrained(args.sd, subfolder="text_encoder")
            .eval()
            .requires_grad_(False)
            .cuda()
        )
        self.vae = (
            AutoencoderKL.from_pretrained(args.sd, subfolder="vae")
            .eval()
            .requires_grad_(False)
        )
        self.unet = UNet2DConditionModel.from_pretrained(
            args.sd, subfolder="unet"
        ).requires_grad_(False)
        self.model = StageOne(self.unet, self.vae.decoder)
        self.use_tsd = True if use_tsd is None else bool(use_tsd)
        if not training:
            ckpt = torch.load(
                args.weights / "ogdiffsr_stage1.pt",
                map_location="cpu",
                weights_only=True,
            )
            if isinstance(ckpt, dict) and "model" in ckpt:
                state = ckpt["model"]
                if use_tsd is None and "use_tsd" in ckpt:
                    self.use_tsd = bool(ckpt["use_tsd"])
            else:
                state = ckpt
            self.model.load_state_dict(state, strict=True)
            self.model.requires_grad_(False)
        else:
            self.unet.enable_gradient_checkpointing()
        self.unet.cuda().train(training)
        self.model.cuda().train(training)
        self.vae.cuda()
        self.ram = (
            ram(
                pretrained=str(args.ram),
                image_size=384,
                vit="swin_l",
                delete_tag_index=[],
            )
            .eval()
            .requires_grad_(False)
            .cuda()
            .half()
        )
        self.cached = {}
        if full:
            self.ogb = CalibratedOGB(args.weights, use_detail=use_detail).eval().cuda()
            if fast:
                self.ogb = Graph(self.ogb)
        if fast:
            from .fused import fuse

            fuse(self.vae.decoder)

    @torch.no_grad()
    def tags(self, rgb):
        x = F.interpolate(
            rgb, (384, 384), mode="bilinear", align_corners=False, antialias=True
        )
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return self.ram.generate_tag(x.half())[0][0].replace(" | ", ", ")

    @torch.no_grad()
    def encode(self, prompt):
        if prompt in self.cached:
            return self.cached[prompt]
        tokens = self.tokenizer(
            prompt,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        embedding = self.text(tokens.input_ids.cuda())[0]
        if not prompt or self.fast:
            if len(self.cached) >= 16:
                self.cached.pop(next(iter(self.cached)))
            self.cached[prompt] = embedding
        return embedding

    def predict(self, up, low, hr=None, joint=True):
        prompt = self.tags((up if hr is None else hr) * 0.5 + 0.5)
        if hr is not None:
            prompt = "" if random.random() < 0.5 else prompt + ", "
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scale = self.vae.config.scaling_factor
            z = self.vae.encode(up).latent_dist.sample() * scale
            if torch.is_grad_enabled():
                z = z.requires_grad_(True)
            restored = self.model.restore(self.unet, z, self.encode(prompt)) / scale
            if not joint:
                return self.vae.decode(restored).sample.float().clamp(-1, 1), None, None
            return self.model.tsd(self.vae, restored, low)

    @torch.no_grad()
    def render(self, path, seedname=None, use_tsd=None):
        joint = self.use_tsd if use_tsd is None else bool(use_tsd)
        with Image.open(path) as im:
            im = im.convert("RGB")
            if min(im.size) < 26 or any(n % 2 for n in im.size):
                raise ValueError("Expected even LR size, at least 26 per side")
            low = tensor(im, "cpu").contiguous().cuda()
            up = (
                tensor(
                    im.resize(tuple(4 * n for n in im.size), Image.Resampling.BICUBIC),
                    "cpu",
                )
                .contiguous()
                .cuda()
                * 2
                - 1
            )
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(
                (123 + zlib.crc32((seedname or path.name).encode())) % 2**32
            )
            outputs = self.predict(up, low * 2 - 1, joint=joint)
            y = outputs[1] if joint else outputs[0]
        if not torch.isfinite(y).all():
            raise FloatingPointError(path)
        return low.contiguous(memory_format=torch.channels_last), align(
            y, up, self.fast
        )

    @torch.no_grad()
    def infer(self, path, destination, dior=False, use_ogb=True):
        low, base = self.render(path, path.stem + ".jpg" if dior else path.name)
        save(self.ogb(low, base) if use_ogb else base, destination)
