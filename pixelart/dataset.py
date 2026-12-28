"""Build, verify and load captioned pixel-art datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .config import load_config
from .icons import BACKGROUND, pilot

DEFAULT = Path("data/pilot")


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {number} must be an object")
            yield row


def imported(path):
    for row in records(path):
        filename = row.pop("file", None)
        if not isinstance(filename, str):
            raise ValueError("Expected an image file path")
        source = (path.parent / filename).resolve()
        if not source.is_relative_to(path.parent.resolve()):
            raise ValueError("Image must be inside the manifest directory")
        with Image.open(source, formats=["PNG"]) as image:
            if image.is_animated:
                raise ValueError(f"Animated PNG unsupported: {source}")
            yield image, row


def prepare(image, size):
    rgba = image.convert("RGBA")
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), BACKGROUND)
    canvas.paste(rgba, ((side - image.width) // 2, (side - image.height) // 2), rgba)
    return canvas.resize((size, size), Image.Resampling.NEAREST)


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def validate(rows):
    ids, hashes, families = set(), set(), {}
    policies = {row.get("policy", "family") for row in rows}
    if policies not in ({"family"}, {"pair"}):
        raise ValueError("Inconsistent split policy")
    paired = policies == {"pair"}
    pairs = set()
    train_objects, train_colors = set(), set()
    for row in rows:
        for field in ("id", "family", "caption", "source", "license", "sha256"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Invalid or missing {field}")
        key = row["id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", key) or key in ids:
            raise ValueError(f"Invalid or duplicate id: {key}")
        if row["sha256"] in hashes:
            raise ValueError(f"Duplicate image: {key}")
        split = row.get("split")
        if split not in ("train", "val"):
            raise ValueError(f"Invalid split: {key}")
        family = row["family"].strip().casefold()
        if paired:
            color = row.get("color")
            if not isinstance(color, str) or not color.strip():
                raise ValueError("Missing color")
            color = color.strip().casefold()
            if split == "train":
                train_objects.add(family)
                train_colors.add(color)
            family = (family, color)
            if family in pairs:
                raise ValueError("Duplicate object-color pair")
            pairs.add(family)
        if families.setdefault(family, split) != split:
            raise ValueError(f"Family in both splits: {family}")
        ids.add(key)
        hashes.add(row["sha256"])
    if set(families.values()) != {"train", "val"}:
        raise ValueError("Supply both train and val families")
    if any(obj not in train_objects or color not in train_colors for obj, color in pairs):
        raise ValueError("Held-out pairs require known objects and colors")


def verify(root, size):
    rows = list(records(root / "manifest.jsonl"))
    validate(rows)
    for row in rows:
        path = root / "images" / (row["id"] + ".png")
        with Image.open(path, formats=["PNG"]) as image:
            if image.mode != "RGB" or image.size != (size, size) or digest(image) != row["sha256"]:
                raise ValueError(f"Image verification failed: {path}")
    return rows


def preview(root, rows):
    """Show the first 36 records for visual inspection in manifest order."""
    from PIL import ImageDraw

    sheet = Image.new("RGB", (4 * 156, ((min(len(rows), 36) + 3) // 4) * 144), "#111426")
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows[:36]):
        x, y = i % 4 * 156, i // 4 * 144
        with Image.open(root / "images" / (row["id"] + ".png")) as image:
            sheet.paste(image.resize((112, 112), Image.Resampling.NEAREST), (x + 22, y + 5))
        color = "#7ae4ff" if row["split"] == "val" else "#fff9df"
        draw.text((x + 78, y + 126), row["id"][:23], fill=color, anchor="mm", font_size=12)
    sheet.save(root / "preview.png")


def build(root, size, manifest=None, *, source=None):
    if root.exists():
        raise FileExistsError(f"{root} already exists. Use --verify or a fresh --output.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "images").mkdir(parents=True)
        rows = []
        samples = source if source is not None else (imported(manifest) if manifest else pilot())
        for index, (image, row) in enumerate(samples):
            if not manifest and source is None:
                row["split"] = "val" if row["family"] == "heart" else "train"
            rgb = prepare(image, size)
            row["sha256"] = digest(rgb)
            rows.append(row)
            rgb.save(stage / f"{index}.png")
        validate(rows)
        with (stage / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for index, row in enumerate(rows):
                (stage / f"{index}.png").rename(stage / "images" / (row["id"] + ".png"))
                print(json.dumps(row, sort_keys=True, ensure_ascii=False), file=out)
        verify(stage, size)
        preview(stage, rows)
        stage.rename(root)
    return rows


class PixelDataset(Dataset):
    def __init__(self, root=DEFAULT, split="train", size=64):
        self.root = Path(root)
        self.rows = [r for r in verify(self.root, size) if r["split"] == split]
        if not self.rows:
            raise ValueError(f"Empty or unknown split: {split}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / "images" / (row["id"] + ".png")) as image:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        return {"image": pixels.float().div(127.5).sub(1), "caption": row["caption"], "id": row["id"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        config = load_config(args.config) if args.config else load_config()
        if args.verify:
            rows = verify(args.output, config.image_size)
        else:
            rows = build(args.output, config.image_size, args.manifest)
        n = sum(row["split"] == "train" for row in rows)
        print(f"Verified {args.output} | {n} train | {len(rows) - n} val | {config.image_size}px RGB")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
