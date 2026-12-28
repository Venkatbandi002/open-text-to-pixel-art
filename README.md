# Open Text-to-Pixel-Art

A small, from-scratch text-to-image model that generates **64x64 pixel art** from text prompts - built as a learning project to understand generative modeling (diffusion, text conditioning) from the ground up, rather than fine-tuning an existing giant model.

## What is this?

This repo is my attempt to build a working text-to-image pipeline end-to-end, at a scale I can actually train, iterate on, and understand every part of - not just call an API. The output domain is pixel art, and the target resolution is 64x64.

## Why pixel art, and why 64x64?

Mostly hardware. I'm building and training this on a laptop with an **RTX 3050 (6GB VRAM)** and **16GB RAM** - nowhere near enough to train a general-purpose text-to-image model from scratch. Pixel art at 64x64 is a scoped-down problem that's actually trainable on that setup:

- Low resolution means no need for a separate VAE / latent-space compression step - diffusion can run directly in pixel space.
- Pixel art's limited color palettes and blocky structure make the target distribution simpler to learn than photorealistic images.
- It's small enough to get real, complete training runs (and real mistakes to learn from) on consumer hardware, instead of only ever running inference on someone else's checkpoint.

## Status

**Phases 8 and 9.** [PixelForge](docs/phase-8.md) runs locally and supports 64×64 inventory sprites plus 64×64 and experimental 128×128 solid icons. See the [scaling report](docs/phase-9.md) and [quality report](docs/phase-7.md). Checkpoints, datasets and encoder weights stay local.

## Open the studio

With the local environment, MiniLM and trained checkpoints available, run `./Start-Studio.ps1` in PowerShell or `.\.phase0\Scripts\python.exe -m pixelart.studio` from the repository root. Open [PixelForge](http://127.0.0.1:7861/). See [setup and controls](docs/phase-8.md) for details.

## Quick start on Windows

Run these PowerShell commands from the repository root with Python 3.10 and uv. If you already have the Phase 0 environment, skip the first two commands to reuse its CUDA installation.

```powershell
python -m venv --without-pip .phase0
uv pip install --python .phase0\Scripts\python.exe torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .phase0\Scripts\python.exe -r requirements.txt
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"
.\.phase0\Scripts\python.exe -m pixelart
.\.phase0\Scripts\python.exe -m unittest discover -s tests -v
```

For a CPU-only installation, replace `cu128` with `cpu` in the PyTorch index URL. Select `.phase0\Scripts\python.exe` as the project interpreter in your editor.

The check creates a synthetic RGB image, converts it to a normalized batch and verifies that one AdamW step updates a small convolution. Expect `PASS` and a batch shape of `(8, 3, 64, 64)`. It writes no images or checkpoints.

### Experiment settings

Copy [configs/base.json](configs/base.json) to try other settings. Use `--config` to load the copy and `--device` to override device selection for one run.

```powershell
.\.phase0\Scripts\python.exe -m pixelart --config configs/base.json --device cuda
```

- `auto` uses CUDA when available and falls back to CPU. Explicit `cuda` fails if unavailable. CPU uses FP32.
- The baseline uses 64×64 images, batch size 8, learning rate 0.0001 and mixed precision on CUDA. The check also accepts 128×128.
- Seed 42 initializes Python, NumPy and PyTorch. Different hardware can still produce slightly different results.
- Keep local datasets in `data/`, run outputs in `runs/` and weights in `checkpoints/`. Git ignores these directories.

## Build the pilot dataset

Run the first command once per new dataset directory. The second checks an existing build.

```powershell
.\.phase0\Scripts\python.exe -m pixelart.dataset
.\.phase0\Scripts\python.exe -m pixelart.dataset --verify
```

Open `data/pilot/preview.png` to inspect the icons. See [dataset preparation](docs/phase-2.md) to import captioned PNGs or load batches.

## Check diffusion

With the dataset in place, run the following to check known-noise reconstruction and generate `runs/phase3/diffusion.png`.

```powershell
.\.phase0\Scripts\python.exe -m experiments.phase3
```

The experiment checks the forward equation at every timestep. See [Phase 3](docs/phase-3.md) for the distinction between mathematical reconstruction and learned denoising.

## Train and sample

After building the pilot, use a fresh output directory for a new training run. If you already have the local checkpoint, skip training and run the sampling command directly.

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"
.\.phase0\Scripts\python.exe -m pixelart.train --steps 8000
.\.phase0\Scripts\python.exe -m pixelart.sample --grid 4 --seed 123
```

Open `runs/phase4/samples.png`. Omit `--grid 4` to see unconstrained DDIM samples. See the [Phase 4 guide](docs/phase-4.md) for checkpoint and resume commands.

## Generate from a prompt

After Phase 4, download the encoder once and train the conditional model. Skip the first two commands if the encoder and Phase 5 checkpoint are already present.

```powershell
.\.phase0\Scripts\python.exe -m pixelart.text
.\.phase0\Scripts\python.exe -m pixelart.train --text --steps 4000 --interval 1000
.\.phase0\Scripts\python.exe -m pixelart.sample --prompt "a blue sword" --count 1 --output runs/phase5/blue-sword.png
```

See the [Phase 5 guide](docs/phase-5.md) for prompt examples, guidance settings and the evaluation command.

## Sample the expanded icon model

With the Phase 6 checkpoint installed locally, try a prompt from the larger icon set.

```powershell
.\.phase0\Scripts\python.exe -m pixelart.sample --checkpoint runs/phase6/latest.pt --prompt "a red heart" --count 1 --output runs/phase6/heart.png
```

See [Phase 6](docs/phase-6.md) for dataset attribution, setup, benchmark and held-out pair evaluation.

Add `--clean-icon` to get a flat two-color PNG from the Phase 6 checkpoint. To reproduce the [quality comparisons](docs/phase-7.md), run `.\.phase0\Scripts\python.exe -m experiments.phase7` after building the Phase 6 dataset.

## Resolution plan

The 64×64 and 128×128 solid models train on the same underlying 32×32 grid. The larger output uses four pixels per grid cell along each axis. It does not add detail to the original artwork.

## Planned approach

- **Data:** begin with original inventory sprites. After the overfitting check, expand with licensed captioned assets and evaluate synthetic pairs for quality.
- **Text conditioning:** frozen MiniLM token features and masked cross-attention.
- **Model:** an 8.68M-parameter text-conditioned U-Net initialized from the Phase 4 model.
- **Training:** DDPM noise prediction with random text dropout to support classifier-free guidance during sampling.
- **Sampling:** DDIM sampling for reasonably fast inference.

## Roadmap

- [x] Architecture and hardware feasibility
- [x] Python environment, configuration and runtime checks
- [x] Pilot dataset generation, import and verification
- [x] Forward diffusion, reconstruction and DDPM reverse step
- [x] Unconditional U-Net and pilot overfitting test
- [x] DDIM sampling script and first local checkpoint
- [x] Larger captioned dataset and held-out object-color pairs
- [x] GPU training throughput benchmark
- [x] Text encoder integration
- [x] Text-conditioned U-Net
- [x] Training loop with classifier-free guidance
- [x] Evaluation and two-color cleanup for solid icons
- [x] Local studio with generation history and PNG export
- [x] 128×128 solid icon training and sampling

## Hardware

Target hardware is a single consumer laptop GPU (RTX 3050, 6GB VRAM, 16GB RAM). Keeping everything trainable on modest hardware is part of the point of this project.

## Follow along

This is a learning-in-public project - built and documented as I go, including the mistakes. Issues, suggestions, and PRs are welcome, especially from anyone else exploring generative modeling on constrained hardware.
