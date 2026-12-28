# Phase 9 — 128×128 scaling

**Use the 64×64 model and 2× PNG for clean 128×128 sprites.** The experimental 128×128 model fits on the laptop but often produces broken outlines. Pixel doubling preserves the smaller model's shape. Neither approach adds source detail.

## Controlled comparison

The source masks, palette and withheld pairs follow [Phase 6](phase-6.md). Each 32×32 source cell now spans 4×4 output pixels. The new model starts from the Phase 6 averaged weights, uses a fresh optimizer and runs diffusion directly on 128×128 tensors. Batch size was reduced to 16. The previous checkpoints are unchanged.

| Metric | Phase 6 | Phase 9 |
| --- | ---: | ---: |
| Native side | 64 | 128 |
| Updates in this run | 4,000 | 2,000 |
| Examples processed in this run | 256,000 | 32,000 |
| Seen pairs matching both labels | 489/494 | 119/494 |
| Held-out pairs matching both labels | 485/494 | 104/494 |
| Held-out color matches | 494/494 | 494/494 |

Both runs used the same 247 held-out combinations, two seeds, guidance 1.5 and 50 DDIM steps. Scoring uses closest foreground silhouette and dominant color. The different training budgets prevent attributing the entire gap to resolution. At 128×128, peak PyTorch reserved memory was 2,076 MiB and throughput ranged from 363 to 386 images/s. Fixed training noise MSE fell from 0.02529 to 0.00686 while prompt accuracy stayed poor. Inspect the saved comparisons before increasing the training budget.

## Reproduce

Start with the Phase 6 archive, text encoder and checkpoint. Use fresh output folders. The dataset builder preserves the MIT license alongside the new images.

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"
.\.phase0\Scripts\python.exe -m experiments.icons6 --size 128
.\.phase0\Scripts\python.exe -m pixelart.train --text --transfer --base runs/phase6/latest.pt --config configs/phase9.json --data data/icons128 --output runs/phase9 --grid 4 --channels-last --steps 2000 --interval 500
.\.phase0\Scripts\python.exe -m experiments.phase6 --root runs/phase9
```

Open `runs/phase9/comparison-123.png` and `comparison-124.png` for visual examples, and `scores.csv` for per-prompt results. In [PixelForge](phase-8.md), choose **Solid icons · 128 × 128 (experimental)** for native generation.
