"""Paired quality and wording checks for the frozen Phase 6 checkpoint."""
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from experiments.phase6 import classify
from pixelart.dataset import PixelDataset
from pixelart.diffusion import DDPM
from pixelart.palette import COLORS, clean_icon
from pixelart.sample import load_model, sample
from pixelart.text import encode, guided

ROOT = Path("runs/phase7")
ALIASES = {"home": "house", "fire": "flame", "trash": "garbage bin",
           "plane": "airplane", "lightbulb": "light bulb", "shopping cart": "shopping trolley",
           "cog": "gear", "bolt": "lightning bolt", "pc": "desktop computer",
           "envelope": "mail envelope", "heart": "love heart", "moon": "crescent moon"}
UNSEEN = ["a green dragon", "a blue whale", "a red bicycle", "a purple butterfly",
          "a yellow giraffe", "an orange fox", "a blue sailboat", "a green cactus"]


def sheet(path, titles, entries):
    width = 126
    canvas = Image.new("RGB", (182 + width*len(titles), 46+110*len(entries)), "#101425")
    draw = ImageDraw.Draw(canvas)
    for j, title in enumerate(titles):
        draw.text((235+width*j, 23), title, anchor="mm", fill="#84e5ff", font_size=15)
    for i, (label, tiles) in enumerate(entries):
        y = 44 + i*110
        draw.text((12, y+48), label, anchor="lm", font_size=15)
        for j, tile in enumerate(tiles):
            rgb = ((tile + 1)*127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            canvas.paste(Image.fromarray(rgb).resize((96, 96), Image.Resampling.NEAREST),
                         (187+width*j, y))
    canvas.save(path)


def quality(batch, targets):
    """Measure absolute error in 8-bit RGB levels and target-specific foreground IoU."""
    bg = targets[:, :, :1, :1]
    fg = (targets != bg).any(1)
    ink = (targets * fg[:, None]).sum((2, 3)) / fg.sum((1, 2))[:, None]
    actual = (batch - ink[:, :, None, None]).square().sum(1) < (batch - bg).square().sum(1)
    err = (batch - targets).abs().mean(1) * 127.5
    def masked(mask):
        return (err * mask).sum((1, 2)) / mask.sum((1, 2))
    return {"mae": err.mean((1, 2)), "background": masked(~fg), "foreground": masked(fg),
            "iou": (fg & actual).sum((1, 2)) / (fg | actual).sum((1, 2))}


@torch.inference_mode()
def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, size, step = load_model(Path("runs/phase6/latest.pt"), device, True)
    data = PixelDataset("data/icons6", "val", size)
    targets = torch.stack([item["image"] for item in data]).to(device)
    masks = (targets[:, :, ::2, ::2] != targets[:, :, :1, :1]).any(1).flatten(1).float()
    lookup = {r["family"]: i for i, r in enumerate(data.rows)}
    selected = [lookup[name] for name in ALIASES]
    prompts = [f"a {r['color']} {r['family']}" for r in data.rows]
    prompts += [f"Please draw the {prompts[i][2:]} as a pixel icon." for i in selected]
    prompts += [f"{'an' if data.rows[i]['color'] == 'orange' else 'a'} {data.rows[i]['color']} {alias}"
                for i, alias in zip(selected, ALIASES.values())]
    prompts += UNSEEN
    features = tuple(a.to(device) for a in encode(prompts + [""]))
    schedule = DDPM().to(device)
    n, m = len(data), len(selected)
    rows, novel = [], []
    ROOT.mkdir(parents=True, exist_ok=True)
    for seed in (207, 208):
        initial = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(seed)).to(device)
        chunks = []
        for i in range(0, len(prompts), 32):
            count = min(32, len(prompts)-i)
            context = tuple(torch.cat([a[i:i+count], a[-1:]]) for a in features)
            chunks.append(sample(guided(model, context, 1.5), schedule,
                                 initial.repeat(count, 1, 1, 1), steps=50, grid=2))
        raw = torch.cat(chunks)
        if not torch.isfinite(raw).all():
            raise ValueError("Non-finite sample")
        cleaned = clean_icon(raw)
        for mode, images in [("raw", raw), ("clean", cleaned)]:
            shapes, colors, _ = classify(images, masks)
            indices = list(range(n)) + selected * 2
            metrics = {k: v.tolist() for k, v in quality(images[:len(indices)], targets[indices]).items()}
            for j, idx in enumerate(indices):
                kind = ("short" if j < n else "sentence" if j < n+m else "synonym")
                color = list(COLORS)[colors[j]] if colors[j] >= 0 else "none"
                rows.append(dict(seed=seed, mode=mode, kind=kind, prompt=prompts[j],
                                 target=data.rows[idx]["id"], subset=idx in selected,
                                 nearest=data.rows[shapes[j]]["family"], ink=color,
                                 both=int(shapes[j] == idx and color == data.rows[idx]["color"]),
                                 **{k: v[j] for k, v in metrics.items()}))
        novel.append(raw[-len(UNSEEN):])
        if seed == 207:
            picks = ["bell", "camera", "crown", "fire", "heart", "moon", "robot", "star"]
            sheet(ROOT/"quality.png", ["Raw", "Clean", "Target"],
                  [(prompts[i][2:], [raw[i], cleaned[i], targets[i]]) for i in map(lookup.get, picks)])
            sheet(ROOT/"language.png", ["Short", "Sentence", "Synonym", "Target"],
                  [(alias, [raw[i], raw[n+j], raw[n+m+j], targets[i]])
                   for j, (i, alias) in enumerate(zip(selected, ALIASES.values()))])
        print("Finished seed", seed, flush=True)
    sheet(ROOT/"unseen.png", ["Seed 207", "Seed 208"],
          [(p, [x[i] for x in novel]) for i, p in enumerate(UNSEEN)])
    with (ROOT/"results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"update": step}
    for mode in ("raw", "clean"):
        for group in ("all", "short", "sentence", "synonym"):
            subset = [r for r in rows if r["mode"] == mode and
                      (r["kind"] == "short" if group == "all" else r["kind"] == group and r["subset"])]
            summary[f"{mode}_{group}"] = dict(count=len(subset), matches=sum(r["both"] for r in subset),
                **{k: round(sum(r[k] for r in subset)/len(subset), 5) for k in metrics})
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    run()
