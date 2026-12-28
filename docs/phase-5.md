# Phase 5 — Text conditioning

## Generate a sprite

From the project root, follow the [README setup](../README.md#generate-from-a-prompt) first. Once the local encoder and checkpoint exist, inference works offline.

```powershell
.\.phase0\Scripts\python.exe -m pixelart.sample --prompt "a purple mushroom" --count 1 --seed 123 --output runs/phase5/mushroom.png
.\.phase0\Scripts\python.exe -m experiments.phase5
```

Use red, blue, green or purple with potion, shield, crystal, sword, ring, book, mushroom or treasure chest. Single images are 64×64 RGB PNGs. Larger counts produce enlarged contact sheets. Text mode defaults to 50 DDIM steps, guidance 1.5 and a 4×4 grid constraint. Use `--grid 1` for unconstrained output. Omitting the prompt selects the original Phase 4 model.

## Training

The [encoder](../pixelart/text.py) uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) with frozen weights on CPU. It tokenizes to at most 32 positions including special tokens. Training encodes 32 short prompts, 32 full captions and one empty string once per launch. Token features and masks stay in memory for the run.

The [U-Net](../pixelart/unet.py) starts from Phase 4's averaged weights. Two four-head cross-attention blocks at 4×4 and 8×8 use image queries and 384-dimensional token features. Masked mean features also condition the timestep embedding. Zero-initialized output projections preserve the original predictions at the start. Only the U-Net's 8,680,176 parameters train.

The [trainer](../pixelart/train.py) randomly chooses a short or full caption and replaces 10% with empty text. The [sampler](../pixelart/sample.py) computes the empty prediction plus guidance times the difference between the prompted and empty predictions. Scale 0 ignores the prompt. Scale 1 uses the conditional prediction directly.

The original 8,000-update checkpoint stays under `runs/phase4`. The new run saved `runs/phase5/latest.pt` after 4,000 additional updates. Fixed training noise MSE went from 0.030137 to 0.024659. To continue, use `python -m pixelart.train --text --resume --steps 5000` in the project environment. Use the same data, settings and encoder.

## Prompt control and limits

[Evaluation](../experiments/phase5.py) uses the same initial Gaussian tensor for all 36 short prompts within each seed from 123 through 126. Each result is assigned the nearest of all 36 reference images by RGB Euclidean distance. Object and color labels come from that nearest icon. This measures resemblance on a tiny, fixed palette. It cannot measure originality or broad language understanding.

| Guidance | Training object /128 | Training color /128 | Both /128 | Held-out heart /16 | Held-out color /16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16 | 32 | 4 | 0 | 4 |
| 1 | 128 | 128 | 128 | 0 | 16 |
| 1.5 | 128 | 128 | 128 | 0 | 16 |
| 3 | 128 | 128 | 128 | 0 | 16 |

Inspect `runs/phase5/prompts-1.5.png`, `held-1.5.png` and `scores-1.5.csv`. The model reproduces known object-color pairs. For hearts it produces familiar objects in the requested color. All four colors of every training object were included in training. A future compositional test should withhold specific pairs while keeping each individual object and color represented.
