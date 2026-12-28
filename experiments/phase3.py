"""Check known-noise reconstruction and plot forward diffusion on the pilot."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from pixelart.config import BASE_CONFIG, load_config
from pixelart.dataset import DEFAULT, PixelDataset
from pixelart.diffusion import DDPM
from pixelart.runtime import initialize


def plot(schedule, clean, output):
    # Hold epsilon fixed across columns to isolate the effect of the schedule.
    noise = torch.randn_like(clean)
    columns = [("Clean", clean)]
    for step in (1, 50, 150, 300, 500, 1000):
        t = torch.full((len(clean),), step - 1, device=clean.device)
        noisy = schedule.add_noise(clean, t, noise)
        columns.append((f"Step {step}", noisy))
    columns.append(("Recovered", schedule.predict_clean(noisy, t, noise)))

    sheet = Image.new("RGB", (8 * 136 + 24, 136 * len(clean) + 90), "#101425")
    draw = ImageDraw.Draw(sheet)
    draw.text((16, 10), "Forward diffusion   /   1,000 steps", fill="#ffffff", font_size=20)
    for col, (label, batch) in enumerate(columns):
        x = 16 + col * 136
        draw.text((x + 64, 51), label, anchor="mm", font_size=15,
                  fill="#7ae4ff" if col in (0, 7) else "#ffffff")
        pixels = ((batch.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1)
        for row, rgb in enumerate(pixels.cpu().numpy()):
            tile = Image.fromarray(rgb).resize((128, 128), Image.Resampling.NEAREST)
            sheet.paste(tile, (x, 68 + row * 136))
    draw.text((16, sheet.height - 23), "Recovered using the exact noise added at step 1,000. No neural network involved.",
              fill="#b7c2dc", font_size=14)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


@torch.no_grad()
def run(config, root, output):
    device = initialize(config)
    schedule = DDPM().to(device)
    data = PixelDataset(root, size=config.image_size)
    # Test every image at every step, keeping the largest intermediate bounded.
    peak = torch.zeros((), device=device)
    for batch in DataLoader(data, batch_size=config.batch_size):
        clean = batch["image"].to(device)
        for chunk in torch.arange(schedule.steps, device=device).split(16):
            t = chunk.repeat_interleave(len(clean))
            x = clean.repeat(len(chunk), 1, 1, 1)
            noise = torch.randn_like(x)
            noisy = schedule.add_noise(x, t, noise)
            recovered = schedule.predict_clean(noisy, t, noise)
            peak = torch.maximum(peak, (recovered - x).abs().amax())
    if not peak.item() < 1e-4:
        raise RuntimeError(f"Reconstruction error too large: {peak.item()}")
    print(f"PASS | {device} | {len(data)} images x {schedule.steps} steps | max error {peak.item():.3e}")
    indices = torch.linspace(0, len(data) - 1, min(3, len(data))).round().long()
    plot(schedule, torch.stack([data[i.item()]["image"] for i in indices]).to(device), output)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=Path("runs/phase3/diffusion.png"))
    args = parser.parse_args()
    run(load_config(args.config), args.data, args.output)
