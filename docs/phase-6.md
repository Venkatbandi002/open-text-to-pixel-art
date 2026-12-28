# Phase 6 — Scaling to new object and color combinations

## Dataset and scope

The [builder](../experiments/icons6.py) uses the [HackerNoon Pixel Icon Library](https://github.com/hackernoon/pixel-icon-library/tree/5fe05c9c81a3eb43448e820b4521307102c248e7) under its [MIT license](https://github.com/hackernoon/pixel-icon-library/blob/5fe05c9c81a3eb43448e820b4521307102c248e7/LICENSE). Copyright (c) 2023 HackerNoon. The original notice is copied to `data/icons6/LICENSE`. Keep it with any distributed derivatives.

This separate experiment uses flat symbols from the 24px solid set. The 248 source shapes include a plain book already used as a Phase 5 prompt. Excluding it leaves 247 distinct silhouettes. Each alpha mask is centered on a 32×32 background, colored red, blue, green, purple, yellow or orange and doubled to 64×64. Captions come from filenames and palette labels. Each 2×2 output block corresponds to one source pixel.

The sorted shape index modulo six selects one held-out color per shape before training. The 1,235 training images and 247 held-out images share object names and colors but no exact pair. This measures recombination of familiar attributes. It does not test unknown objects. The original dataset still uses family-level separation.

## Reproduce

Start with the README environment, frozen MiniLM files and the Phase 5 checkpoint. The builder expects a new output directory. Training writes to a separate run directory. Use a fresh run name if reproducing alongside a completed run.

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD\runs\torch-cache"
New-Item -ItemType Directory -Force data/source | Out-Null
Invoke-WebRequest https://codeload.github.com/hackernoon/pixel-icon-library/zip/5fe05c9c81a3eb43448e820b4521307102c248e7 -OutFile data/source/icons.zip
.\.phase0\Scripts\python.exe -m experiments.icons6
.\.phase0\Scripts\python.exe -m experiments.bench6
.\.phase0\Scripts\python.exe -m pixelart.train --text --transfer --base runs/phase5/latest.pt --config configs/phase6.json --data data/icons6 --output runs/phase6 --grid 2 --channels-last --steps 4000 --interval 1000
.\.phase0\Scripts\python.exe -m experiments.phase6
```

Transfer initializes the U-Net from Phase 5 averaged weights with a fresh optimizer. For continuation replace `--transfer --base runs/phase5/latest.pt` with `--resume` and increase the cumulative target. The dataset and token features remain in GPU memory during training. The frozen CPU text encoder processes up to 64 captions at once.

## RTX 3050 measurements

The [benchmark](../experiments/bench6.py) uses 10 warm-up and 50 timed synthetic optimizer updates per layout with FP16 autocast, AdamW and gradient clipping. Rates exclude evaluation, checkpoint writes, dataset indexing and moving-average updates. Reserved memory is the PyTorch allocator peak for the channels-last run.

| Batch | Contiguous images/s | Channels-last images/s | Reserved MiB |
| ---: | ---: | ---: | ---: |
| 8 | 346.8 | 355.1 | 202 |
| 16 | 727.1 | 718.6 | 224 |
| 32 | 1294.6 | 1347.3 | 296 |
| 64 | 1657.1 | 1707.2 | 442 |

Most of the throughput gain came from larger batches. Short measurements on a laptop also vary with clock speed and temperature. The fastest tested setting was batch 64 with channels-last memory layout.

The real run processed 256,000 examples with replacement. The four 1,000-update intervals averaged 969, 1,226, 1,549 and 1,543 training images/s respectively, excluding evaluation and checkpoint writes. The final evaluation logged 206.8 seconds from training initialization, excluding dataset and encoder setup and the last preview. Fixed training noise MSE fell from 0.186579 to 0.013093.

## Held-out pairs

The [evaluation](../experiments/phase6.py) compares one training color and one held-out color per shape. Within each seed (123 and 124), every prompt starts from the same Gaussian tensor. Sampling uses 50 DDIM steps, a 2×2 grid and guidance 1.5. Reference images are used for scoring only.

Each generated grid cell is assigned its closest RGB palette entry including the background. The most frequent foreground color determines the color label. The reference silhouette with the highest foreground intersection over union determines the object label. The scorer first recovered all 1,482 clean reference labels. It always picks a closest silhouette for nonempty images, so a match can still have poor edges or speckles.

| Split | Shape | Color | Both |
| --- | ---: | ---: | ---: |
| Seen pairs | 489/494 | 494/494 | 489/494 (99.0%) |
| Held-out pairs | 485/494 | 494/494 | 485/494 (98.2%) |

The nine held-out misses include confusing heading 3 with heading 2 and a camera with a video camera. Inspect `runs/phase6/scores.csv` and `comparison-123.png` for details. The yellow heart was withheld, but five other heart colors appeared in training. These scores only describe this six-color symbol set and the tested seeds. Phase 5 used a different scoring method and excluded the entire heart shape.
