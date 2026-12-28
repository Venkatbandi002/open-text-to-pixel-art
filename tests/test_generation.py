import unittest

import torch

from pixelart.diffusion import DDPM
from pixelart.sample import sample
from pixelart.unet import UNet


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_shapes_conditioning_and_gradients(self):
        model = UNet()
        x = torch.randn(1, 3, 64, 64).repeat(2, 1, 1, 1)
        result = model(x, torch.tensor([1, 888]))
        self.assertEqual(result.shape, x.shape)
        self.assertFalse(torch.allclose(result[0], result[1]))
        DDPM().training_loss(model, x).backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_ddim_perfect_prediction(self):
        schedule = DDPM(steps=50)
        clean = torch.rand(2, 3, 8, 8) * 2 - 1
        noise = torch.randn_like(clean)
        initial = schedule.add_noise(clean, torch.tensor([49, 49]), noise)
        seen = []

        def oracle(x, t):
            seen.append(t[0].item())
            torch.testing.assert_close(x, schedule.add_noise(clean, t, noise))
            return noise

        result = sample(oracle, schedule, initial, steps=8)
        torch.testing.assert_close(result, clean)
        self.assertEqual(len(seen), 8)
        self.assertEqual((seen[0], seen[-1]), (49, 0))
        with self.assertRaises(ValueError):
            sample(oracle, schedule, initial, steps=51)

    def test_grid_and_seed(self):
        initial = torch.randn(2, 3, 16, 16)
        schedule = DDPM(steps=20)
        model = UNet().eval()
        a = sample(model, schedule, initial, steps=5, grid=4)
        b = sample(model, schedule, initial.clone(), steps=5, grid=4)
        torch.testing.assert_close(a, b)
        blocks = a.reshape(2, 3, 4, 4, 4, 4)
        torch.testing.assert_close(blocks, blocks[:, :, :, :1, :, :1].expand_as(blocks))
        self.assertTrue((a.abs() <= 1).all())
        with self.assertRaises(ValueError):
            sample(model, schedule, initial, steps=5, grid=3)
