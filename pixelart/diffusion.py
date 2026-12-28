"""Pixel-space DDPM. Index 0 is the first noisy step, not the clean input."""
import torch
from torch import nn
from torch.nn import functional as F


class DDPM(nn.Module):
    def __init__(self, steps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()
        if type(steps) is not int or steps < 2 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Expected at least two steps and 0 < beta_start <= beta_end < 1")
        self.steps = steps
        # Compute cumulative products and differences before rounding to float32.
        beta = torch.linspace(beta_start, beta_end, steps, dtype=torch.float64)
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        previous = torch.cat((torch.ones_like(cumulative[:1]), cumulative[:-1]))
        variance = beta * (1 - previous) / (1 - cumulative)
        self.register_buffer("signal", cumulative.sqrt().float())
        self.register_buffer("sigma", (1 - cumulative).sqrt().float())
        self.register_buffer("inv_sqrt_alpha", alpha.rsqrt().float())
        self.register_buffer("noise_weight", (beta / (1 - cumulative).sqrt()).float())
        self.register_buffer("posterior_std", variance.sqrt().float())

    def _check(self, x, t, noise):
        if x.ndim != 4 or not x.is_floating_point():
            raise ValueError("Expected floating point images [batch, channels, height, width]")
        if t.shape != (x.size(0),) or t.dtype != torch.long:
            raise ValueError("Expected one int64 timestep per image")
        if noise.shape != x.shape or not noise.is_floating_point():
            raise ValueError("Expected floating point noise matching the image shape")
        if not (x.device == noise.device == t.device == self.signal.device):
            raise ValueError("Move schedule, images, noise and timesteps to the same device")
        if t.device.type == "cpu" and ((t < 0) | (t >= self.steps)).any():
            raise ValueError("Timestep outside schedule")

    @staticmethod
    def _at(values, t):
        return values.index_select(0, t)[:, None, None, None]

    def add_noise(self, clean, t, noise):
        """Sample q(x_t | clean) directly with supplied standard Gaussian noise."""
        self._check(clean, t, noise)
        return self._at(self.signal, t) * clean + self._at(self.sigma, t) * noise

    def predict_clean(self, noisy, t, predicted_noise):
        """Invert the forward equation without clipping reconstruction errors."""
        self._check(noisy, t, predicted_noise)
        return (noisy - self._at(self.sigma, t) * predicted_noise) / self._at(self.signal, t)

    def reverse_step(self, noisy, t, predicted_noise, innovation=None):
        """Sample one adjacent step using fixed posterior variance (zero at index 0)."""
        self._check(noisy, t, predicted_noise)
        if innovation is None:
            innovation = torch.randn_like(noisy)
        else:
            self._check(noisy, t, innovation)
        mean = self._at(self.inv_sqrt_alpha, t) * (
            noisy - self._at(self.noise_weight, t) * predicted_noise
        )
        return mean + self._at(self.posterior_std, t) * innovation

    def training_loss(self, model, clean):
        """Sample an independent timestep and noise target per training example."""
        t = torch.randint(self.steps, (len(clean),), device=clean.device)
        target = torch.randn_like(clean)
        predicted = model(self.add_noise(clean, t, target), t)
        self._check(clean, t, predicted)
        return F.mse_loss(predicted.float(), target.float())
