"""Score seen and held-out color prompts with matched shapes and seeds."""
import argparse
import csv
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw
import torch

from pixelart.dataset import PixelDataset
from pixelart.diffusion import DDPM
from pixelart.sample import load_model, sample
from pixelart.text import captions, encode, guided
from pixelart.icons import BACKGROUND
from experiments.icons6 import COLORS


def classify(images, masks):
    """Vote on palette color and find the silhouette with maximum intersection over union."""
    palette = images.new_tensor([ImageColor.getrgb(c) for c in [BACKGROUND, *COLORS.values()]])
    palette = palette / 127.5 - 1
    pixels = images[:, :, ::2, ::2].flatten(2).transpose(1, 2).contiguous()
    labels = torch.cdist(pixels, palette).argmin(2)
    foreground = (labels != 0).float()
    overlap = foreground @ masks.T
    union = foreground.sum(1, keepdim=True) + masks.sum(1) - overlap
    iou, shapes = (overlap / union.clamp_min(1)).max(1)
    votes = torch.stack([(labels == i).sum(1) for i in range(1, len(palette))], 1)
    colors = votes.argmax(1).masked_fill(votes.sum(1) == 0, -1)
    return shapes.tolist(), colors.tolist(), iou.tolist()


def comparison(rows, result, refs, expected, output):
    names = ["bell", "camera", "crown", "fire", "heart", "moon", "robot", "star"]
    sheet = Image.new("RGB", (600, 515), "#101425")
    draw = ImageDraw.Draw(sheet)
    for x in (0, 300):
        draw.text((x + 48, 12), "Generated", fill="#89dafa", font_size=15)
        draw.text((x + 169, 12), "Target", font_size=15)
    for i, name in enumerate(names):
        j = next(k for k, r in enumerate(rows) if r["family"] == name and r["split"] == "val")
        x, y = i % 2 * 300, i // 2 * 118 + 38
        for offset, tensor in [(44, result[j]), (146, refs[expected[j]])]:
            rgb = ((tensor + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            sheet.paste(Image.fromarray(rgb).resize((92, 92), Image.Resampling.NEAREST), (x+offset, y))
        draw.text((x + 141, y + 102), f"{rows[j]['color']} {name}", anchor="mm", font_size=14)
    sheet.save(output)


@torch.inference_mode()
def evaluate(root, seeds, scale):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, size, step = load_model(root / "latest.pt", device, True)
    schedule = DDPM().to(device)
    data = "data/icons128" if size == 128 else "data/icons6"
    train = PixelDataset(data, size=size)
    held = PixelDataset(data, "val", size)
    refs = torch.stack([item["image"] for split in (train, held) for item in split]).to(device)
    all_rows = train.rows + held.rows
    masks = (refs[len(train):, :, ::2, ::2] != refs[len(train):, :, :1, :1]).any(1).flatten(1).float()
    shapes, colors, ious = classify(refs, masks)
    if any(held.rows[shapes[i]]["family"] != row["family"] or colors[i] < 0
           or list(COLORS)[colors[i]] != row["color"] or ious[i] < 0.99
           for i, row in enumerate(all_rows)):
        raise ValueError("Scoring failed to recover labels from clean reference images")
    # Use one seen example per shape. Rotate the selected training color.
    groups = {}
    for i, row in enumerate(train.rows):
        groups.setdefault(row["family"], []).append(i)
    expected = [groups[r["family"]][i % len(groups[r["family"]])] for i, r in enumerate(held.rows)]
    expected.extend(range(len(train), len(all_rows)))
    rows = [all_rows[i] for i in expected]
    features = tuple(a.to(device) for a in encode(captions(rows)[:len(rows)] + [""]))
    scores = []
    for seed in seeds:
        noise = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(seed)).to(device)
        outputs = []
        for i in range(0, len(rows), 32):
            n = min(32, len(rows) - i)
            context = tuple(torch.cat((a[i:i+n], a[-1:])) for a in features)
            outputs.append(sample(guided(model, context, scale), schedule,
                                  noise.repeat(n, 1, 1, 1), steps=50, grid=model.sample_grid))
        result = torch.cat(outputs)
        if not torch.isfinite(result).all():
            raise RuntimeError("Non-finite samples")
        comparison(rows, result, refs, expected, root / f"comparison-{seed}.png")
        shapes, colors, ious = classify(result, masks)
        for k, row in enumerate(rows):
            shape = held.rows[shapes[k]]["family"] if ious[k] else "none"
            color = list(COLORS)[colors[k]] if colors[k] >= 0 else "none"
            obj_ok, color_ok = row["family"] == shape, row["color"] == color
            scores.append((row["split"], seed, row["id"], shape, color, ious[k],
                           obj_ok, color_ok, obj_ok and color_ok))
        print(f"Finished seed {seed} with checkpoint {step}", flush=True)
    with (root / "scores.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["split", "seed", "requested", "nearest_shape", "dominant_color", "best_iou",
                         "object", "color", "both"])
        writer.writerows(scores)
    for split in ("train", "val"):
        group = [s for s in scores if s[0] == split]
        print(split, len(group), "object, color, both", [sum(col) for col in list(zip(*group))[6:]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase6"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 124])
    parser.add_argument("--guidance", type=float, default=1.5)
    args = parser.parse_args()
    evaluate(args.root, args.seeds, args.guidance)
