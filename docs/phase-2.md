# Phase 2 — Captioned inventory icons

The first experiment asks whether the denoiser can memorize a tiny dataset. The [sprite generator](../pixelart/icons.py) defines nine original 16×16 shapes with four palette variants each. Nearest-neighbor scaling yields 64×64 RGB images. Each source pixel becomes a 4×4 block. No downloads or pretrained models are involved.

| Split | Families | Images |
| --- | --- | ---: |
| train | potion, shield, crystal, sword, ring, book, mushroom, treasure chest | 32 |
| val | heart | 4 |

All variants of a shape stay together. The four hearts provide a check on a new silhouette. They are too closely related to estimate generalization. Use fixed training examples for the initial overfitting experiment. Defer augmentation and larger data collection until that works.

## Load a batch

Run the [README setup](../README.md#build-the-pilot-dataset) first. From the repository root, use the following in Python.

```python
import torch
from torch.utils.data import DataLoader
from pixelart.config import load_config
from pixelart.dataset import PixelDataset
from pixelart.runtime import initialize

config = load_config()
device = initialize(config)
train = PixelDataset("data/pilot", split="train", size=config.image_size)
loader = DataLoader(train, batch_size=config.batch_size, shuffle=True,
                    generator=torch.Generator().manual_seed(config.seed))
batch = next(iter(loader))
images = batch["image"].to(device)
print(images.shape, batch["id"][0], batch["caption"][0])
```

Images are float32 in [−1, 1] with shape [batch, channels, height, width]. Each sample carries a caption and ID. For unconditional training, use only the image. The loader checks both splits at initialization.

## Import local PNGs

Use one UTF-8 JSON object per line in a source manifest. Paths are relative to its directory and must stay inside it. Replace the example metadata with actual source and license information before importing.

```jsonl
{"id":"axe-1","file":"icons/axe.png","family":"axe","split":"train","caption":"a steel axe","source":"local collection A","license":"example only"}
{"id":"bow-1","file":"icons/bow.png","family":"bow","split":"val","caption":"a wooden bow","source":"local collection B","license":"example only"}
```

```powershell
.\.phase0\Scripts\python.exe -m pixelart.dataset --manifest data/source/items.jsonl --output data/items-v1
.\.phase0\Scripts\python.exe -m pixelart.dataset --output data/items-v1 --verify
```

Use unique lowercase IDs with digits, hyphens or underscores. Assign both splits in advance, grouping recolors, derivatives and related sprites under a common family. Aim for roughly 10% held out when scaling up. Use one static PNG per item. The importer centers images without stretching, fills transparency and padding with `#20243b` and resizes with nearest-neighbor sampling. Review the results for lost details.

The output contains `images/<id>.png`, a `manifest.jsonl` with SHA-256 hashes of decoded RGB bytes, and a preview of up to 36 records. Existing output directories are protected. Use a new directory for changed inputs or a different resolution. Pass the same `--config` when building and verifying a custom size.

Validation rejects missing metadata, duplicate IDs, identical normalized pixels, family overlap and changed image hashes. It cannot verify rights, caption accuracy or visually similar copies. Review those separately before training on external data.
