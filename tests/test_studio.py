import io
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import torch

from pixelart.studio import Engine, double_png, history, validate
from pixelart.sample import sample
from pixelart.diffusion import DDPM


class StudioTests(unittest.TestCase):
    settings = dict(prompt="a yellow star", seed=123, model="large", clean=True, guidance=1.5, count=4)

    def test_double_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sprite.png"
            source = Image.new("RGB", (64, 64))
            source.putpixel((12, 19), (255, 80, 12))
            source.save(path)
            with Image.open(io.BytesIO(double_png(path))) as image:
                self.assertEqual(image.size, (128, 128))
                for y in range(128):
                    for x in range(128):
                        self.assertEqual(image.getpixel((x, y)), source.getpixel((x//2, y//2)))

    def test_settings(self):
        self.assertEqual(validate(self.settings), self.settings)
        for key, value in [("prompt", " "), ("seed", -1), ("model", "inventory"),
                           ("guidance", float("nan")), ("count", 99), ("model", "../test")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(self.settings | {key: value})

    def test_progress(self):
        steps = []
        x = torch.zeros(1, 3, 128, 128)
        result = sample(lambda a, t: a, DDPM(), x, 3, 4, lambda i, n: steps.append((i, n)))
        self.assertEqual(steps, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(result.shape, x.shape)

    def test_save_and_reload(self):
        with TemporaryDirectory() as tmp, patch("pixelart.studio.ROOT", Path(tmp)), \
             patch("torch.cuda.is_available", return_value=False), \
             patch("pixelart.studio.encode", return_value=(torch.zeros(2, 3, 384),)), \
             patch("pixelart.studio.sample", return_value=torch.zeros(4, 3, 128, 128)):
            engine = Engine()
            engine.encoder = object()
            engine.models["large"] = (type("MockModel", (), {"sample_grid": 4})(), 128, 1)
            result = engine.generate(self.settings)
            self.assertEqual(history(), [result])
            with Image.open(Path(tmp) / result["id"] / "3.png") as image:
                self.assertEqual(image.size, (128, 128))
