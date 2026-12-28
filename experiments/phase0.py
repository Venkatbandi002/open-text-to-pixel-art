"""Synthetic U-Net training probe. No dataset, encoder or checkpoints required."""
import argparse
import time

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, inputs), nn.SiLU(),
                                   nn.Conv2d(inputs, width, 3, padding=1))
        self.time = nn.Linear(256, width)
        self.second = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
                                    nn.Conv2d(width, width, 3, padding=1))
        self.skip = nn.Identity() if inputs == width else nn.Conv2d(inputs, width, 1)

    def forward(self, x, t):
        h = self.first(x) + self.time(t)[:, :, None, None]
        return self.skip(x) + self.second(h)


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        widths = [64, 128, 192, 256]
        self.stem = nn.Conv2d(3, 64, 3, padding=1)
        self.down = nn.ModuleList(nn.Conv2d(a, b, 3, 2, 1)
                                  for a, b in zip(widths, widths[1:]))
        self.enc = nn.ModuleList(Block(w, w) for w in widths)
        self.mid = nn.ModuleList([Block(256, 256), Block(256, 256)])
        self.attn = nn.ModuleDict({
            str(w): nn.MultiheadAttention(w, 4, kdim=512, vdim=512, batch_first=True)
            for w in widths[2:]
        })
        self.dec = nn.ModuleList(Block(w + prev, w)
                                 for w, prev in zip(widths, widths[1:] + [256]))
        self.out = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x, t, tokens):
        x = self.stem(x)
        skips = []
        for i, block in enumerate(self.enc):
            if i:
                x = self.down[i - 1](x)
            x = block(x, t)
            skips.append(x)
        for block in self.mid:
            x = block(x, t)
        for i in reversed(range(4)):
            if i < 3:
                x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.dec[i](torch.cat((x, skips[i]), dim=1), t)
            if i >= 2:
                q = x.flatten(2).transpose(1, 2)
                h, _ = self.attn[str(x.size(1))](q, tokens, tokens, need_weights=False)
                x = x + h.transpose(1, 2).reshape_as(x)
        return self.out(x)


def benchmark(batch, size, steps):
    torch.manual_seed(42)
    model = Probe().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    x = torch.randn(batch, 3, size, size, device="cuda")
    t = torch.randn(batch, 256, device="cuda")
    tokens = torch.randn(batch, 77, 512, device="cuda", dtype=torch.float16)
    target = torch.randn_like(x)
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for i in range(steps + 10):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.mse_loss(model(x, t, tokens), target)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not torch.stack(losses).isfinite().all() or opt.state[model.stem.weight]["step"].item() != steps + 10:
        raise RuntimeError("Non-finite loss or skipped optimizer update")
    print(torch.cuda.get_device_name(), torch.__version__, sum(p.numel() for p in model.parameters()))
    print(f"{size=} {batch=} {steps=} {steps * batch / elapsed:.1f} images/s "
          f"{torch.cuda.max_memory_allocated()/2**20:.0f} MiB allocated "
          f"{torch.cuda.max_memory_reserved()/2**20:.0f} MiB reserved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--size", type=int, choices=[64, 128], default=64)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    if args.batch < 1 or args.steps < 1:
        parser.error("batch and steps must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA PyTorch and a compatible GPU are required")
    benchmark(args.batch, args.size, args.steps)
