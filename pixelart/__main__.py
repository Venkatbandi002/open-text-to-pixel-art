"""Check image conversion and a synthetic optimizer step on the selected device."""
import argparse
import platform
from dataclasses import replace
from pathlib import Path

import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn

from .config import BASE_CONFIG, DEVICES, Config, load_config
from .runtime import initialize


def check(config: Config) -> None:
    device = initialize(config)
    amp = config.mixed_precision and device.type == "cuda"
    print(f"Python {platform.python_version()} | torch {torch.__version__} | "
          f"NumPy {np.__version__} | Pillow {PIL.__version__}")
    print(f"Device {device} | FP16 autocast {amp} | seed {config.seed}")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        print(f"{gpu.name} | {gpu.total_memory / 2**20:.0f} MiB | CUDA {torch.version.cuda}")

    size = config.image_size
    pixels = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)
    batch = rgb.to(device).float().div(127.5).sub(1).repeat(config.batch_size, 1, 1, 1)
    layer = nn.Conv2d(3, 3, 3, padding=1).to(device)
    before = layer.weight.detach().clone()
    optimizer = torch.optim.AdamW(layer.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
        loss = nn.functional.mse_loss(layer(batch), batch)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    if not torch.isfinite(loss) or not torch.isfinite(layer.weight).all():
        raise RuntimeError("Non-finite loss or weights")
    if torch.equal(before, layer.weight):
        raise RuntimeError("Optimizer did not update weights")
    print(f"PASS | batch {tuple(batch.shape)} | AdamW update | loss {loss.item():.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--device", choices=DEVICES)
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        if args.device:
            config = replace(config, device=args.device)
        check(config)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
