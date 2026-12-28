"""Compare conditional U-Net update rates on the current GPU."""
import time

import torch
from pixelart.diffusion import DDPM
from pixelart.unet import UNet


def bench(batch, layout):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = UNet(True).cuda().to(memory_format=layout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    schedule = DDPM().cuda()
    x = torch.randn(batch, 3, 64, 64, device="cuda").to(memory_format=layout)
    context = torch.randn(batch, 32, 384, device="cuda"), torch.ones(batch, 32, dtype=torch.bool, device="cuda")
    for i in range(60):
        if i == 10:
            torch.cuda.synchronize()
            start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = schedule.training_loss(lambda a, t: model(a, t, context), x)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    assert torch.isfinite(loss) and optimizer.state[next(model.parameters())]["step"].item() == 60
    print(batch, layout, round(50*batch/elapsed, 1), "images/s",
          round(torch.cuda.max_memory_reserved()/2**20), "MiB reserved")


if __name__ == "__main__":
    for n in (8, 16, 32, 64):
        for layout in (torch.contiguous_format, torch.channels_last):
            bench(n, layout)
