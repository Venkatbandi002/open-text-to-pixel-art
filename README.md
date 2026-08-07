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

🚧 **Early stage.** This repo is just getting started - see the roadmap below for where things stand.

## Resolution plan

Starting at **64x64** to build and validate the full pipeline (data → training → sampling) with fast iteration and low VRAM overhead. Once that's working end-to-end, the plan is to bump up to **128x128**, which should still fit comfortably on the training hardware above.

## Planned approach

- **Data:** bootstrap a captioned dataset - synthetic pairs generated from existing pixel-art-style Stable Diffusion checkpoints (downscaled to 64x64 with nearest-neighbor), mixed with small existing captioned pixel-art datasets.
- **Text conditioning:** a frozen, small pretrained text encoder (e.g. a CLIP text encoder or a MiniLM sentence-transformer) - not trained from scratch.
- **Model:** a compact U-Net (roughly 10–30M params) for pixel-space diffusion, with text conditioning via cross-attention.
- **Training:** standard DDPM/DDIM noise-prediction objective, plus classifier-free guidance (randomly dropping the text condition during training).
- **Sampling:** DDIM sampling for reasonably fast inference.

## Roadmap

- [ ] Dataset generation pipeline
- [ ] Text encoder integration
- [ ] U-Net architecture
- [ ] Training loop with classifier-free guidance
- [ ] Sampling script
- [ ] First trained checkpoint + sample outputs
- [ ] Evaluation and quality iteration
- [ ] (stretch) simple demo interface

## Hardware

Developed and trained on a single consumer laptop GPU (RTX 3050, 6GB VRAM, 16GB RAM). Keeping everything trainable - not just runnable - on modest hardware is part of the point of this project.

## Follow along

This is a learning-in-public project - built and documented as I go, including the mistakes. Issues, suggestions, and PRs are welcome, especially from anyone else exploring generative modeling on constrained hardware.
