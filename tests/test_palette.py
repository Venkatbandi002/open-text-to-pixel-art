import unittest

import torch
from PIL import ImageColor

from experiments.phase7 import quality
from pixelart.icons import BACKGROUND
from pixelart.palette import COLORS, clean_icon


class PaletteTests(unittest.TestCase):
    def test_cleanup_is_per_image_and_idempotent(self):
        colors = [BACKGROUND, *COLORS.values()]
        rgb = torch.tensor([ImageColor.getrgb(c) for c in colors]) / 127.5 - 1
        icons = rgb[0, :, None, None].expand(len(COLORS), 3, 8, 8).clone()
        icons[:, :, 3, 1:6] = rgb[1:, :, None]
        noisy = icons + 0.05
        fixed = clean_icon(noisy)
        torch.testing.assert_close(fixed, icons)
        torch.testing.assert_close(clean_icon(fixed), fixed)
        metrics = quality(fixed, icons)
        self.assertTrue((metrics["iou"] == 1).all())
        self.assertTrue((metrics["mae"] == 0).all())

    def test_empty_background(self):
        bg = torch.tensor(ImageColor.getrgb(BACKGROUND)) / 127.5 - 1
        x = bg[None, :, None, None].expand(2, 3, 8, 8)
        torch.testing.assert_close(clean_icon(x), x)
