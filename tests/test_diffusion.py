import math
import unittest

import torch

from pixelart.diffusion import DDPM


class DiffusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.schedule = DDPM()
        self.x = torch.rand(3, 3, 8, 8) * 2 - 1
        self.eps = torch.randn_like(self.x)
        self.t = torch.tensor([0, 499, 999])

    def test_schedule(self):
        s = self.schedule
        self.assertEqual(s.steps, 1000)
        self.assertAlmostEqual(s.sigma[0].item(), 0.01)
        self.assertAlmostEqual(s.signal[-1].item() ** 2, 0.0000403583)
        self.assertTrue((s.signal.diff() < 0).all())
        torch.testing.assert_close(s.signal.square() + s.sigma.square(), torch.ones(1000))

    def test_mixed_timesteps(self):
        noisy = self.schedule.add_noise(self.x, self.t, self.eps)
        for i, step in enumerate(self.t.tolist()):
            cumulative = math.prod(1 - (0.0001 + j * 0.0199 / 999) for j in range(step + 1))
            expected = math.sqrt(cumulative) * self.x[i] + math.sqrt(1 - cumulative) * self.eps[i]
            torch.testing.assert_close(noisy[i], expected)
        recovered = self.schedule.predict_clean(noisy, self.t, self.eps)
        torch.testing.assert_close(recovered, self.x, atol=1e-4, rtol=0)

    def test_reverse_matches_posterior(self):
        # Compare epsilon prediction with the independent clean-image posterior.
        s = DDPM(3, 0.1, 0.3)
        t = torch.arange(3)
        noisy = s.add_noise(self.x, t, self.eps)
        z = torch.randn_like(noisy)
        result = s.reverse_step(noisy, t, self.eps, z)
        previous = 1.0
        for i, beta in enumerate((0.1, 0.2, 0.3)):
            cumulative = previous * (1 - beta)
            mean = (math.sqrt(previous) * beta * self.x[i]
                    + math.sqrt(1 - beta) * (1 - previous) * noisy[i]) / (1 - cumulative)
            variance = beta * (1 - previous) / (1 - cumulative)
            torch.testing.assert_close(result[i], mean + math.sqrt(variance) * z[i])
            previous = cumulative
        torch.testing.assert_close(result[0], self.x[0])

    def check_training(self, device):
        s = self.schedule.to(device)
        layer = torch.nn.Conv2d(3, 3, 1).to(device)
        loss = s.training_loss(lambda x, t: layer(x), self.x.to(device))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(layer.weight.grad).all())
        self.assertGreater(layer.weight.grad.norm().item(), 0)

    def test_training(self):
        self.check_training("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda(self):
        self.check_training("cuda")
        noisy = self.x.cuda()
        result = self.schedule.reverse_step(noisy, self.t.cuda(), self.eps.cuda())
        self.assertTrue(torch.isfinite(result).all())

    def test_invalid_inputs(self):
        for t in (self.t.float(), self.t[:1], self.t - 1, self.t + 1):
            with self.assertRaises(ValueError):
                self.schedule.add_noise(self.x, t, self.eps)
        with self.assertRaises(ValueError):
            self.schedule.add_noise(self.x, self.t, self.eps[:1])
        with self.assertRaises(ValueError):
            DDPM(beta_end=1)
