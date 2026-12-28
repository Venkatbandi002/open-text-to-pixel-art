# Phase 3 — Diffusion fundamentals

Run `python -m experiments.phase3` from the project root using the project interpreter after building the pilot. The experiment reads the training split and writes `runs/phase3/diffusion.png`. Use `--config`, `--data` or `--output` to change the defaults.

## How a training example is made

The [implementation](../pixelart/diffusion.py) follows the [DDPM paper](https://arxiv.org/pdf/2006.11239), particularly equations 4, 7, 11 and 14. The schedule increases the per-step variance β linearly from 0.0001 to 0.02 over 1,000 steps. Code indices 0 through 999 correspond to displayed steps 1 through 1,000. The clean input sits outside that range.

At step t, multiply the retained fractions (1 − β) through t to get the cumulative signal power. Its square root is the signal coefficient. The remaining power determines the noise coefficient.

```text
signal = sqrt(cumulative_power)
sigma  = sqrt(1 - cumulative_power)
noisy  = signal * clean + sigma * noise
clean_estimate = (noisy - sigma * predicted_noise) / signal
```

This gives a direct sample at any step. During training, draw one random index per image and a Gaussian noise tensor. The denoiser receives the noisy batch and the indices. Its loss is the mean squared difference between its output and the noise used to make that batch.

```python
from pixelart.diffusion import DDPM

# The Phase 4 model will accept (noisy_images, timestep_indices).
schedule = DDPM().to(device)
loss = schedule.training_loss(model, images)
loss.backward()
```

## What the check proves

The experiment supplies the **exact noise** in the inverse equation and checks the largest absolute error across all pixels before clipping. The RTX 3050 run on 32 training images × 1,000 steps reached 0.00003594, below the 0.0001 threshold. At the last step, the signal coefficient is about 0.00635, so dividing by it magnifies errors. Keep the schedule and reconstruction in float32 even when the model uses mixed precision.

The plot holds noise fixed across columns for each image to show the effect of the coefficients. Each column represents a direct sample at its indicated step. Only the display clips to [−1, 1]. The recovered column uses the full floating-point tensor and known noise from step 1,000. A network still has to learn to estimate that noise.

## One reverse step

`reverse_step(noisy, t, predicted_noise)` moves back one adjacent step. It computes the DDPM mean from the predicted noise and adds fresh Gaussian noise scaled by the posterior standard deviation. At index zero the variance vanishes. The optional `innovation` argument supplies a fixed random draw for testing. This method does not skip steps like DDIM.

[Tests](../tests/test_diffusion.py) compare the reverse result against the posterior derived directly from the clean input, exercise mixed timesteps and check gradients on CPU and CUDA. If PyTorch inherits an inaccessible cache directory, set `$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"` in the current PowerShell session before running tests.
