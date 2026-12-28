# Phase 7 — Icon quality and prompt wording

The [Phase 6 checkpoint](phase-6.md) is unchanged. The optional [cleanup step](../pixelart/palette.py) assigns each pixel its nearest palette color, counts foreground votes, then maps every pixel to the background or the winning ink, whichever is closer. This removes most speckles from solid symbols. It discards shading, so it is disabled by default.

## Reproduce

Use the Phase 6 model, dataset and local MiniLM files. Run these commands from the project root in PowerShell.

```powershell
.\.phase0\Scripts\python.exe -m experiments.phase7
.\.phase0\Scripts\python.exe -m pixelart.sample --checkpoint runs/phase6/latest.pt --prompt "a yellow heart" --seed 207 --count 1 --clean-icon --output runs/phase7/heart.png
```

The [experiment](../experiments/phase7.py) writes paired measurements to `runs/phase7/results.csv`, aggregates to `summary.json` and three comparison sheets. Raw means 50 DDIM steps, guidance 1.5 and the usual 2×2 grid. Clean uses the same generated tensor with palette cleanup. References are used for scoring and display only.

## Image quality

All 247 held-out combinations were sampled with seeds 207 and 208. Scores average over 494 images. RGB mean absolute error uses the 0–255 scale before PNG rounding. Background and foreground masks come from each target. Silhouette overlap measures intersection over union against the requested shape, assigning each generated pixel to the nearer of the two target colors.

| Metric | Raw | Clean |
| --- | ---: | ---: |
| Overall RGB error | 6.180 | 0.111 |
| Background RGB error | 4.890 | 0.117 |
| Foreground RGB error | 10.684 | 0.103 |
| Mean silhouette overlap | 99.56% | 99.56% |
| Closest shape and dominant color correct | 489/494 | 489/494 |

The two-tone palette fits this benchmark exactly. Lower pixel error shows better palette fidelity and says little about artistic quality on more varied images. A wrong silhouette can remain sharply drawn. See `quality.png`.

## Language checks

For 12 held-out pairs the same two seeds were tested with three phrasings. The Phase 6 closest-mask and dominant-color scorer gave the same match counts before and after cleanup.

| Wording | Example | Both correct |
| --- | --- | ---: |
| Training template | a red cog | 24/24 |
| Sentence | Please draw the red cog as a pixel icon. | 21/24 |
| Synonym | a red gear | 15/24 |

See `language.png` and the exact prompts in the CSV. Some synonyms admit multiple visual interpretations. The score measures the intended dataset label. The small paired subset cannot establish general language performance.

The 16 samples in `unseen.png` test eight unfamiliar subjects with the same seeds. Colors were recognizable, but the shapes did not reliably depict the subjects. These have no reference masks and receive no automated accuracy score.

## Multicolored follow-up

Two candidate packs list CC0 terms on the creators' pages. [Kettoman’s RPG Essentials](https://kettoman.itch.io/pixel-art-icons-rpg-essentials-16x16) lists 64 transparent 16×16 icons spanning weapons, food, materials and potions. [Myuxen’s Super Cute Cafe Icons](https://myuxen.itch.io/cute-caffee-icons) lists over 100 sprites with related fruit themes. These are research leads only. Neither pack was downloaded or used in training. Start with the RPG pack to match the original inventory domain, check the bundled terms and group variants before splitting. Keep two-tone cleanup off for both.
