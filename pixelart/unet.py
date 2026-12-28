"""Noise predictor with optional token cross-attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Residual(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.conv = nn.Sequential(nn.GroupNorm(8, inputs), nn.SiLU(),
                                  nn.Conv2d(inputs, width, 3, padding=1))
        self.norm = nn.GroupNorm(8, width, affine=False)
        self.condition = nn.Linear(256, 2 * width)
        self.out = nn.Conv2d(width, width, 3, padding=1)
        self.skip = nn.Identity() if inputs == width else nn.Conv2d(inputs, width, 1)

    def forward(self, x, embedding):
        scale, shift = self.condition(embedding)[:, :, None, None].chunk(2, dim=1)
        h = self.norm(self.conv(x)) * (1 + scale) + shift
        return self.skip(x) + self.out(F.silu(h))


class CrossAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, kdim=384, vdim=384, batch_first=True)
        nn.init.zeros_(self.attention.out_proj.weight)

    def forward(self, x, tokens, mask):
        query = self.norm(x.flatten(2).transpose(1, 2))
        delta, _ = self.attention(query, tokens, tokens, key_padding_mask=~mask, need_weights=False)
        return x + delta.transpose(1, 2).reshape_as(x)


class UNet(nn.Module):
    def __init__(self, conditioned=False):
        super().__init__()
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(64) / 64))
        self.time = nn.Sequential(nn.Linear(128, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), nn.Conv2d(48, 128, 3, padding=1))
        self.enc1 = Residual(128, 128)
        self.down1 = nn.Conv2d(128, 192, 4, 2, 1)
        self.enc2 = Residual(192, 192)
        self.down2 = nn.Conv2d(192, 256, 4, 2, 1)
        self.mid = nn.ModuleList([Residual(256, 256) for _ in range(2)])
        self.up2 = nn.ConvTranspose2d(256, 192, 4, 2, 1)
        self.dec2 = Residual(384, 192)
        self.up1 = nn.ConvTranspose2d(192, 128, 4, 2, 1)
        self.dec1 = Residual(256, 128)
        self.head = nn.Sequential(nn.Conv2d(128, 48, 3, padding=1), nn.PixelShuffle(4))
        self.conditioned = conditioned
        if conditioned:
            self.text_norm = nn.LayerNorm(384)
            self.text_time = nn.Linear(384, 256)
            nn.init.zeros_(self.text_time.weight)
            nn.init.zeros_(self.text_time.bias)
            self.text_mid = CrossAttention(256)
            self.text_up = CrossAttention(192)

    def forward(self, x, t, context=None):
        angle = t[:, None] * self.frequencies
        embedding = self.time(torch.cat((angle.cos(), angle.sin()), dim=1))
        if self.conditioned != (context is not None):
            raise ValueError("Text context must match model type")
        if self.conditioned:
            features, mask = context
            tokens = self.text_norm(features)
            pooled = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            embedding = embedding + self.text_time(pooled)
        a = self.enc1(self.stem(x), embedding)
        b = self.enc2(self.down1(a), embedding)
        h = self.down2(b)
        if self.conditioned:
            h = self.text_mid(h, tokens, mask)
        for block in self.mid:
            h = block(h, embedding)
        h = self.dec2(torch.cat((self.up2(h), b), dim=1), embedding)
        if self.conditioned:
            h = self.text_up(h, tokens, mask)
        h = self.dec1(torch.cat((self.up1(h), a), dim=1), embedding)
        # Predict the correction to the noisy input, a good baseline at high noise.
        return x + self.head(h)
