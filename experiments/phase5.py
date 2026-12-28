"""Compare prompts using identical initial noise and nearest pilot icons."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from pixelart.dataset import PixelDataset
from pixelart.diffusion import DDPM
from pixelart.sample import load_model, sample
from pixelart.text import captions, encode, guided


def sheet(rows, pixels, path, scale):
    families = list(dict.fromkeys(row["family"] for row in rows))
    colors = list(dict.fromkeys(row["color"] for row in rows))
    canvas = Image.new("RGB", (152 + 120 * len(colors), 84 + 120 * len(families)), "#101425")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), f"Same noise   /   Seed 123   /   Guidance {scale:g}", font_size=20)
    for i, color in enumerate(colors):
        draw.text((204 + 120*i, 56), color.title(), anchor="mm", font_size=16, fill="#84e5ff")
    for i, family in enumerate(families):
        draw.text((14, 132 + 120*i), family.title(), anchor="lm", font_size=16)
    for row, tile in zip(rows, pixels):
        x = 148 + 120 * colors.index(row["color"])
        y = 76 + 120 * families.index(row["family"])
        canvas.paste(Image.fromarray(tile).resize((112, 112), Image.Resampling.NEAREST), (x, y))
    canvas.save(path)


@torch.inference_mode()
def evaluate(root, scales):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, size, step = load_model(root / "latest.pt", device, True)
    schedule = DDPM().to(device)
    data = PixelDataset(size=size)
    held = PixelDataset(split="val", size=size)
    rows = data.rows + held.rows
    prompts = captions(rows)[:len(rows)]
    context = tuple(a.to(device) for a in encode(prompts + [""]))
    refs = torch.stack([item["image"] for split in (data, held) for item in split]).to(device).flatten(1)
    print(f"Evaluating update {step}")
    for scale in scales:
        predictor = guided(model, context, scale)
        scores = []
        for seed in range(123, 127):
            initial = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(seed))
            result = sample(predictor, schedule, initial.to(device).repeat(len(rows), 1, 1, 1), grid=4)
            if not torch.isfinite(result).all():
                raise RuntimeError("Non-finite sample")
            if seed == 123:
                pixels = ((result + 1)*127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                sheet(data.rows, pixels[:len(data)], root / f"prompts-{scale:g}.png", scale)
                sheet(held.rows, pixels[len(data):], root / f"held-{scale:g}.png", scale)
            nearest = torch.cdist(result.flatten(1), refs).argmin(1).tolist()
            for row, j in zip(rows, nearest):
                match = rows[j]
                scores.append((row["split"], seed, row["id"], match["id"], row["family"] == match["family"],
                               row["color"] == match["color"], row["id"] == match["id"]))
        with (root / f"scores-{scale:g}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["split", "seed", "requested", "nearest", "object", "color", "both"])
            writer.writerows(scores)
        for split in ("train", "val"):
            subset = [s for s in scores if s[0] == split]
            print(f"Guidance {scale:g} | {split} | {len(subset)} trials | object, color, both",
                  [sum(col) for col in list(zip(*subset))[4:]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase5"))
    parser.add_argument("--scales", type=float, nargs="+", default=[0, 1, 1.5, 3])
    args = parser.parse_args()
    evaluate(args.root, args.scales)
