import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageColor
import torch
from torch.utils.data import DataLoader

from pixelart.dataset import PixelDataset, build, validate, verify
from pixelart.icons import BACKGROUND


class DatasetTests(unittest.TestCase):
    def test_compositional_split(self):
        rows = [dict(id=str(i), family=obj, color=color, caption=f"a {color} {obj}",
                     license="fixture", source="test", sha256=str(i), policy="pair", split=split)
                for i, (obj, color, split) in enumerate([
                    ("star", "blue", "train"), ("moon", "red", "train"),
                    ("star", "red", "val"), ("moon", "blue", "val")])]
        validate(rows)
        for change in ({"family": "sun"}, {"color": "pink"}, {"color": "blue"},
                       {"policy": "family"}, {"color": ""}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(rows[:2] + [rows[2] | change, rows[3]])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "pilot"

    def test_pilot(self):
        rows = build(self.root, 64)
        self.assertEqual(rows, build(self.base / "repeat", 64))
        self.assertEqual(len(PixelDataset(self.root, "val")), 4)
        train = PixelDataset(self.root)
        self.assertEqual(len(train), 32)
        self.assertTrue(all(row["family"] != "heart" for row in train.rows))
        for i, batch in enumerate(DataLoader(train, batch_size=8)):
            pixels = batch["image"]
            self.assertEqual(pixels.shape, (8, 3, 64, 64))
            self.assertEqual(pixels.dtype, torch.float32)
            self.assertTrue((pixels.abs() <= 1).all())
            for j, key in enumerate(batch["id"]):
                row = rows[i * 8 + j]
                self.assertEqual(key, row["id"])
                self.assertIn(f"{row['color']} {row['family']}", batch["caption"][j])
                with Image.open(self.root / "images" / f"{key}.png") as image:
                    recovered = ((pixels[j] + 1) * 127.5).round().byte().permute(1, 2, 0)
                    self.assertEqual(recovered.numpy().tobytes(), image.tobytes())

    def test_damage_and_overwrite(self):
        rows = build(self.root, 64)
        with self.assertRaises(FileExistsError):
            build(self.root, 64)
        Image.new("RGB", (64, 64)).save(self.root / "images" / (rows[0]["id"] + ".png"))
        with self.assertRaisesRegex(ValueError, "verification failed"):
            verify(self.root, 64)

    def test_metadata_checks(self):
        rows = build(self.root, 64)
        for change in [{"family": " HEART "}, {"caption": " "}, {"license": ""},
                       {"sha256": rows[-1]["sha256"]}, {"id": "../escape"}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate([rows[0] | change, *rows[1:]])

    def test_import(self):
        manifest = self.base / "source.jsonl"
        rows = []
        for split, name in [("train", "square"), ("val", "bar")]:
            rows.append(dict(id=name, file=name + ".png", source="test", license="fixture",
                             split=split, family=name, caption=name))
            Image.new("RGB", (8, 8), "red").save(self.base / (name + ".png"))
        manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate image"):
            build(self.root, 64, manifest)
        self.assertFalse(self.root.exists())
        bar = Image.new("RGBA", (8, 4), "blue")
        bar.putpixel((0, 0), (255, 0, 0, 0))
        bar.save(self.base / "bar.png")
        build(self.root, 64, manifest)
        with Image.open(self.root / "images/bar.png") as image:
            self.assertEqual(image.getpixel((0, 0)), ImageColor.getrgb(BACKGROUND))
            self.assertEqual(image.getpixel((0, 16)), ImageColor.getrgb(BACKGROUND))
            self.assertEqual(image.getpixel((8, 16)), (0, 0, 255))
