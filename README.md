# OGDiffSR: Observation-Guided One-Step Diffusion for Remote Sensing Image Super-Resolution

Official PyTorch implementation of **OGDiffSR** (*Observation-Guided One-Step Diffusion for Remote Sensing Image Super-Resolution*).

**Senwei Hu**<sup>1</sup>, **Yaoqi Liu**<sup>2</sup>, **Linyao Yang**<sup>1</sup>, **Yibo Wang**<sup>1</sup>, **Yisheng Zhao**<sup>1,\*</sup>, **Yinhe Han**<sup>2</sup>

<sup>1</sup>Hangzhou Institute for Advanced Study, University of Chinese Academy of Sciences, Hangzhou 310024, China  
<sup>2</sup>State Key Lab of Processors, Institute of Computing Technology, Chinese Academy of Sciences, Beijing 100089, China  
<sup>\*</sup>Corresponding author: `zhaoyisheng@ucas.ac.cn`

<p align="center">
  <img src="assets/fig2_architecture.png" width="96%" alt="Overall architecture of OGDiffSR">
</p>

## Overview

**OGDiffSR** harnesses the native low-resolution (LR) physical observation across training supervision, latent decoding, and subpixel reconstruction in a single diffusion step:

1. **Structure-Aware Targets (SAT):** Driven by native LR gradient strength, structural anisotropy, and net polarity, SAT enforces directional signed Haar wavelet alignment along resolved boundaries while matching subband energies by rank within four-connected homogeneous texture regions, incurring zero inference overhead.
2. **Tethered Spectral Decoder (TSD):** Injects native LR cues through outer-ring bottleneck spectral modulation and exact 27-D QR-projected three-band spatial gating, while tethering guided-branch gradients (`1/64`) through the frozen VAE decoding path to preserve direct latent generator supervision.
3. **Observation-Guided Subpixel Bypass (OGB):** Orthogonally decomposes $4\times4$ HR cell discrepancies into cell-mean and zero-mean subspaces, combining an algebraically folded cell-mean readout with an offline closed-form DINOv2-calibrated zero-mean detail kernel under a finite-step quadratic training PSNR bound.

<p align="center">
  <img src="assets/fig1_teaser.png" width="560" alt="Performance-latency frontier and visual comparison on AID-Test">
</p>

---

## Repository Structure

```text
OGDiffSR/
├── assets/
│   ├── fig1_teaser.png              # Performance-efficiency frontier & visual comparison
│   ├── fig2_architecture.png        # Inference, joint training & offline calibration overview
│   └── sat_priors/                  # Pre-estimated training-only SAT lookup & envelope priors
├── ogdiffsr/
│   ├── engine/
│   │   ├── runtime.py               # End-to-end one-step pipeline (eager & accelerated modes)
│   │   ├── fused.py                 # Exact runtime probe & JIT loader for fused GroupNorm-SiLU
│   │   └── fused.cu                 # Inference-only BF16/FP32 fused GroupNorm-SiLU CUDA kernel
│   ├── ogb/
│   │   ├── model.py                 # Orthogonal 4x4 OGB trunk, folded readout & detail kernel
│   │   └── calibration.py           # Two-pass DINOv2 Frechet gradient & active-set solver
│   ├── data.py                      # Paired RGB I/O and split loading helpers
│   ├── generator.py                 # Rank-8 U-Net LoRA adapters & latent residual refinement
│   ├── loss.py                      # Detached DAW spatial weights & dual-branch joint loss
│   ├── metrics.py                   # Spectral metrics, Table V diagnostics & paired bootstrap
│   ├── sat.py                       # Structure-Aware Targets (Eqs. 2-6, S2-S3)
│   └── tsd.py                       # Tethered Spectral Decoder (Eqs. 7-10, S5-S8)
├── scripts/
│   ├── prepare_datasets.py          # Reproducible x4 bicubic & degraded LoveDA data preparation
│   ├── calibrate_sat_priors.py      # Estimation of training-only SAT priors on AID-Train
│   ├── train_stage1.py              # Stage 1: 200k-step generator warmup & joint TSD training
│   ├── render_stage1.py             # Reconstruct AID train/val splits with LR-derived RAM tags
│   ├── train_ogb.py                 # Stage 2: 4:3 interleaved OGB trunk & readout training
│   ├── fold_ogb.py                  # Exact algebraic folding of auxiliary cell-mean readout
│   ├── calibrate_detail.py          # Stage 3: Closed-form zero-mean detail kernel calibration
│   ├── infer.py                     # Single-image or directory x4 super-resolution inference
│   └── evaluate.py                  # Full 9-metric & structural diagnostic evaluation
├── splits/                          # Stratified AID splits & DOTA non-overlapping 512x512 tiles
└── tests/
    └── test_release.py              # Unit & mathematical regression test suite
```

---

## Installation

We recommend **Python 3.10+** and **PyTorch 2.8.0 (CUDA 12.8)** on a BF16-capable NVIDIA GPU:

```bash
pip install -r requirements.txt
pip install --no-deps pyiqa==0.1.16
pip install --no-deps git+https://github.com/xinyu1205/recognize-anything.git
pip install --no-deps -e .
python -m unittest discover -v
```

*(Note: Install `pyiqa==0.1.16` and `recognize-anything` with `--no-deps` as shown above so optional multimodal dependencies do not conflict with `transformers==4.44.2`. The fused GroupNorm-SiLU CUDA kernel in `--fast` mode compiles automatically on Linux with `nvcc`.)*

### Required Public Foundation Weights

- **Stable Diffusion 2.1 Base:** `stabilityai/stable-diffusion-2-1-base` (or community mirror [`Manojb/stable-diffusion-2-1-base`](https://huggingface.co/Manojb/stable-diffusion-2-1-base) containing `tokenizer`, `text_encoder`, `unet`, and `vae` subfolders)
- **Recognize Anything (RAM Swin-L):** [`ram_swin_large_14m.pth`](https://huggingface.co/xinyu1205/recognize_anything_model/blob/main/ram_swin_large_14m.pth) (note: RAM also loads `bert-base-uncased` tokenizer via Hugging Face `transformers`)
- **DINOv2-Base (offline calibration only):** [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base) (loaded automatically during Stage 3 detail calibration; not invoked at inference)

---

## Dataset Preparation

Download the official **AID**, **DIOR**, **DOTA**, and **LoveDA (Val)** datasets, then generate lossless $\times4$ RGB PNG benchmark splits (including the compound blur-plus-heteroscedastic-noise setting on LoveDA-Val):

```bash
python -m scripts.prepare_datasets aid /path/to/AID --out data
python -m scripts.prepare_datasets dior /path/to/DIOR/test --out data
python -m scripts.prepare_datasets dota /path/to/DOTA/test/images --out data
python -m scripts.prepare_datasets loveda /path/to/LoveDA/Val --out data
```

All stratified split manifests (`8,000` train / `1,000` val / `1,000` test on AID, `18,308` non-overlapping $512\times512$ tiles from `864` RGB scenes on DOTA-Test, and the `1,643` common finite-score scene IDs for LoveDA NIQE) are provided in [`splits/`](splits/); the AID splits and external test sets have disjoint image identifiers and file hashes, while clean and degraded LoveDA share the same `1,669` HR references.

---

## Training and Offline Calibration

All training and validation are performed exclusively on **AID**:

### 1. Stage 1: Generator Warmup and Joint TSD Training
Trains the rank-8 LoRA generator and latent residual refiner for `200,000` iterations (`15,000` frozen-VAE warmup iterations followed by joint optimization with TSD under SAT and `1/64` gradient tethering), selecting the best checkpoint on `AID-Val`:

```bash
python -m scripts.train_stage1 \
  --sd /path/to/stable-diffusion-2-1-base \
  --ram /path/to/ram_swin_large_14m.pth \
  --data data \
  --weights weights \
  --max_train_steps 200000 \
  --warmup_steps_frozen_vae 15000
```

### 2. Stage 2: OGB Training and Exact Algebraic Readout Folding
Reconstruct the `AID-Train` and `AID-Val` splits with the frozen Stage-1 model using LR-derived RAM tags, train OGB on $32\times32$ LR crops with $4{:}3$ interleaved trunk and readout updates, and fold the auxiliary cell-mean readout into the trunk via Eq. (12):

```bash
python -m scripts.render_stage1 \
  --sd /path/to/stable-diffusion-2-1-base \
  --ram /path/to/ram_swin_large_14m.pth \
  --data data \
  --weights weights

python -m scripts.train_ogb --data data --weights weights
python -m scripts.fold_ogb --weights weights
```

### 3. Stage 3: Closed-Form Zero-Mean Detail Kernel Calibration
Solve the fidelity-bounded DINOv2 detail kernel $w \in \mathbb{R}^{3\times48\times3\times3}$ in closed form over the `8,000` folded AID training reconstructions at $\eta = 0.04985$ (`0.04984817`):

```bash
python -m scripts.calibrate_detail --data data --weights weights --eta 0.04984817
```

---

## Inference

Place `ogdiffsr_stage1.pt`, `ogdiffsr_ogb_folded.pt`, and `ogdiffsr_detail_kernel.npz` under `weights/` after training and calibration. Input LR RGB PNGs must have even spatial dimensions ($\ge 26$ pixels per side):

```bash
# Standard eager PyTorch inference
python -m scripts.infer \
  --sd /path/to/stable-diffusion-2-1-base \
  --ram /path/to/ram_swin_large_14m.pth \
  --weights weights \
  --input data/aid_test/lr \
  --out outputs/aid_test

# Accelerated deployment (fused GroupNorm-SiLU, GPU LUT AdaIN, CUDA Graph OGB; pass --compare outputs/aid_test to verify RGB equality)
python -m scripts.infer \
  --sd /path/to/stable-diffusion-2-1-base \
  --ram /path/to/ram_swin_large_14m.pth \
  --weights weights \
  --input data/aid_test/lr \
  --out outputs/aid_test_fast \
  --fast
```

*(Note: pass `--dior` when evaluating on `data/dior_test/lr` to match original DIOR filename posterior seeding.)*

---

## Evaluation

Evaluate full-image uncropped 8-bit RGB reconstructions across all nine benchmark metrics (`PSNR`, `SSIM`, `LPIPS`, `DISTS`, `FID`, `NIQE`, `MUSIQ`, `SAM`, `ERGAS`), structural/radiometric diagnostics (`--diagnostics`), and optional `10,000`-resample paired bootstrap 95% confidence intervals (`--paired`):

```bash
python -m scripts.evaluate \
  --data data/aid_test \
  --sr outputs/aid_test \
  --out outputs/scores_aid \
  --diagnostics
```

### Quantitative Summary ($\times4$ SR, Trained Solely on AID)

| Benchmark | Images | Resolution | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | DISTS $\downarrow$ | FID $\downarrow$ | NIQE $\downarrow$ | MUSIQ $\uparrow$ | SAM ($^\circ$) $\downarrow$ | ERGAS $\downarrow$ |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AID-Test** | 1,000 | $600\times600$ | 27.81 | 0.7273 | 0.2364 | 0.0840 | 14.53 | 4.30 | 52.85 | 1.25 | 3.37 |
| **DIOR-Test** (Zero-Shot) | 11,738 | $800\times800$ | 27.85 | 0.7252 | 0.2427 | 0.0779 | 1.43 | 4.24 | 53.03 | 1.19 | 3.26 |
| **DOTA-Test** (Zero-Shot) | 18,308 | $512\times512$ | 35.32 | 0.8524 | 0.2125 | 0.0957 | 2.31 | 5.92 | 41.70 | 0.71 | 2.11 |
| **LoveDA-Val Clean** (Zero-Shot) | 1,669 | $1024\times1024$ | 32.60 | 0.8247 | 0.2056 | 0.0702 | 1.37 | 4.92 | 44.86 | 1.25 | 2.30 |
| **LoveDA-Val Degraded** (Zero-Shot) | 1,669 | $1024\times1024$ | 30.55 | 0.7641 | 0.3395 | 0.1698 | 11.00 | 5.56 | 30.21 | 2.28 | 2.75 |

---

## Citation

```bibtex
@misc{hu2026ogdiffsr,
  title        = {{OGDiffSR}: Observation-Guided One-Step Diffusion for Remote Sensing Image Super-Resolution},
  author       = {Hu, Senwei and Liu, Yaoqi and Yang, Linyao and Wang, Yibo and Zhao, Yisheng and Han, Yinhe},
  year         = {2026},
  howpublished = {\url{https://github.com/HIAS-Zhao/OGDiffSR}},
  note         = {Preprint}
}
```

## License and Acknowledgments

The OGDiffSR source code is released under the [MIT License](LICENSE). Third-party foundation models and datasets ([Stable Diffusion 2.1](https://huggingface.co/stabilityai/stable-diffusion-2-1-base), [Recognize Anything](https://github.com/xinyu1205/recognize-anything), [DINOv2](https://github.com/facebookresearch/dinov2), [pyIQA](https://github.com/chaofengc/IQA-PyTorch), AID, DIOR, DOTA, and LoveDA) remain subject to their respective licenses.
