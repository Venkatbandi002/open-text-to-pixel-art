# Phase 0 — Can we train a pixel-art diffusion model locally?

**Proceed at 64×64 with a batch of 8.** Both resolutions passed the synthetic training check on the RTX 3050 Laptop GPU (6,144 MiB, Windows, driver 621.47, Python 3.10.11, PyTorch 2.10.0+cu128). At the same batch size, 64×64 processed about 2.6 times as many images per second. Keep 128×128 as a later experiment.

| Resolution | Batch | Timed updates | Peak allocated | Peak reserved | Images/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 | 8 | 50 | 472 MiB | 502 MiB | 164.0 |
| 128×128 | 8 | 50 | 1,411 MiB | 1,610 MiB | 63.5 |

Each row is one short run in a fresh process. Reserved memory includes allocated memory. At the observed rates, 10,000 updates of eight images would take about 8 and 21 minutes respectively for the synthetic workload. Real training duration and the number of steps needed for useful images remain unknown.

## Candidate baseline

Start at 64×64 RGB. A single image contains 12,288 values. Working directly on these pixels lets us study denoising without training an autoencoder. Doubling both dimensions quadruples the spatial positions at every level.

| Feature map | Channels | Decoder conditioning |
| --- | ---: | --- |
| 64×64 | 64 | Timestep |
| 32×32 | 128 | Timestep |
| 16×16 | 192 | Timestep and four-head text attention |
| 8×8 | 256 | Timestep and four-head text attention |

The [probe](../experiments/phase0.py) uses one residual block per level in each direction, two extra bottleneck blocks, strided convolutions, nearest-neighbor upsampling and concatenated skips. Its 10,260,739 trainable parameters need about 157 MiB for FP32 weights, gradients and two AdamW moments combined (16 bytes per parameter). Activations, temporary buffers and the CUDA runtime add to that cost.

For the full model, encode each timestep with sinusoidal features and an MLP. Use a frozen CLIP text encoder offline and cache token features for cross-attention. A pooled vector alone would leave only one key for attention to select. At 77 tokens × 512 features × 2 bytes, 10,000 captions need about 752 MiB on disk. Store the attention masks and the empty prompt too. Pin the encoder revision and tokenizer in the cache metadata. [CLIP configuration](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json) · [Cross-attention conditioning](https://arxiv.org/abs/2112.10752)

## Reproduce on Windows

From the repository root with Python 3.10 and uv, use an isolated environment. Skip the first two commands if already provisioned. The [CUDA 12.8 wheel](https://pytorch.org/get-started/previous-versions/) is a large download.

```powershell
python -m venv --without-pip .phase0
uv --no-cache pip install --python .phase0\Scripts\python.exe torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.phase0\Scripts\python.exe experiments\phase0.py --batch 8
.\.phase0\Scripts\python.exe experiments\phase0.py --batch 8 --size 128
```

The probe repeats one random batch with random timestep vectors, token features and targets. It checks finite losses and completed AdamW updates, using FP16 autocast and gradient scaling. Timing excludes 10 warm-up updates. Peak PyTorch memory includes warm-up and excludes allocations outside its allocator. The run excludes data loading, text encoding, sampling and checkpoint I/O. It tests resource use only. The minimal environment emits a missing NumPy warning. The probe uses only PyTorch tensors.

## Proposed learning experiments

1. **Check the diffusion math.** Normalize RGB to [−1, 1]. Start with 1,000 linear noise steps from β = 0.0001 to 0.02. Test recovery of the clean image from known noise at early, middle and late timesteps. Train with mean squared error on predicted noise. [DDPM](https://arxiv.org/abs/2006.11239)
2. **Overfit 32 examples.** Start with centered inventory icons on a consistent background as a proposed pilot. Remove text attention for this test. Keep a fixed set of noise and timestep pairs for evaluation. Require a clear drop in evaluation loss and recognizable silhouettes in fixed-seed samples before scaling. Check that save and reload reproduce the same denoiser output.
3. **Test diversity.** Try 1,000 distinct licensed icons, reserving 10% by asset family before augmentation. Record source, license, caption and hash. Inspect nearest training neighbors for copies. Review 64 fixed seeds for recognizable subjects, sharp edges and variety. Add synthetic images only after checking usage terms, caption accuracy and pixel-grid quality on a small batch.
4. **Test conditioning.** Restore attention, replace 10% of captions with the empty prompt during training and compare guidance scales 1 and 3 at 50 DDIM steps. Use 20 paired prompts changing one attribute at a time, with four shared seeds per pair. Score object and color separately and report held-out combinations separately. [Classifier-free guidance](https://arxiv.org/abs/2207.12598) · [DDIM](https://arxiv.org/abs/2010.02502)

These are starting experiments. Dataset scope, sample counts and hyperparameters remain open. Before a long run, measure 1,000 real updates including data loading, watch for thermal slowdown and keep at least 1 GiB of device memory free. Halve the microbatch and accumulate gradients if needed.
