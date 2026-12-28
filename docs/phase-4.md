# Phase 4 — Unconditional generation

This is a deliberate memorization test. The [trainer](../pixelart/train.py) uses the 32 training images only. Captions and the four validation hearts are excluded. The [sampler](../pixelart/sample.py) needs only a local checkpoint and random noise.

## Reproduce the pilot

Use the [README setup](../README.md#quick-start-on-windows) and build the pilot first. These commands use a separate output directory so the original run stays intact.

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"
.\.phase0\Scripts\python.exe -m pixelart.train --output runs/repeat --steps 4000 --interval 500
.\.phase0\Scripts\python.exe -m pixelart.train --output runs/repeat --resume --steps 8000 --interval 1000
.\.phase0\Scripts\python.exe -m pixelart.sample --checkpoint runs/repeat/latest.pt --output runs/repeat/raw.png --seed 123
.\.phase0\Scripts\python.exe -m pixelart.sample --checkpoint runs/repeat/latest.pt --output runs/repeat/grid.png --seed 123 --grid 4
```

The target step is cumulative. To continue from 8,000 to 9,000, pass `--resume --steps 9000` with the same output directory, configuration, device and dataset. The latest checkpoint replaces its predecessor after a successful write. It includes live and exponentially averaged weights, optimizer and gradient scaler states, random states, settings and training image hashes. Earlier sample sheets and the loss log remain available. Git ignores the entire runs directory.

## RTX 3050 pilot results

| Optimizer updates | Fixed noise MSE |
| ---: | ---: |
| 0 | 0.314408 |
| 1,000 | 0.085431 |
| 2,000 | 0.058408 |
| 4,000 | 0.037829 |
| 8,000 | 0.030137 |

The run resumed from 4,000 updates. After 8,000, a fresh process reloaded the checkpoint and produced a byte-identical copy of the raw seed-123 sample sheet. Raw samples include recognizable swords, chests and a potion alongside speckles and mixed silhouettes. Grid-constrained samples have cleaner edges, with repeated shapes and some color bleed. The model can recover pilot-like objects from random noise. Prompt following and generalization remain untested.

## Design

- The [U-Net](../pixelart/unet.py) packs each 4×4 RGB patch into 48 channels without averaging or discarding pixels. The 16×16, 8×8 and 4×4 feature maps have 128, 192 and 256 channels. Skip connections carry detail back to the decoder. The final pixel shuffle restores 64×64 resolution.
- Sinusoidal timestep features feed a small network that scales and shifts normalized features in each residual block. The output is a correction added to the noisy input to estimate noise. The model has 8,029,296 trainable parameters.
- Each step samples eight images with replacement from the GPU-resident pilot and uses the [Phase 3](phase-3.md) noise loss. AdamW uses a learning rate of 0.0001 with gradient norm clipping at 1. CUDA uses FP16 autocast. This in-memory trainer targets small datasets.
- Evaluation uses exponentially averaged weights and one repeatable noise and timestep pair per training image. Lower fixed MSE measures progress on the training set. It does not measure diversity or generalization.
- Every preview starts from 16 Gaussian tensors generated with seed 123. Deterministic DDIM takes 50 steps. The sampler shows 64×64 results enlarged 2× with nearest-neighbor scaling. The optional `--grid 4` averages each predicted clean image over aligned blocks and recomputes its noise estimate before continuing. This imposes the pilot's known sprite grid without looking at any reference images. Leave it off for free-form artwork.
