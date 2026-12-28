"""Overfit a tiny training split using unconditional or text-conditioned DDPM."""
import argparse
import copy
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .config import BASE_CONFIG, load_config
from .dataset import DEFAULT, PixelDataset
from .diffusion import DDPM
from .runtime import initialize
from .sample import render
from .unet import UNet
from .text import REVISION, captions, encode, guided


def train(config, data, output, steps, interval, resume, conditioned=False, base=None,
          transfer=False, channels_last=False, grid=4):
    device = initialize(config)
    amp = config.mixed_precision and device.type == "cuda"
    dataset = PixelDataset(data, size=config.image_size)
    images = torch.stack([item["image"] for item in dataset]).to(device)
    hashes = [row["sha256"] for row in dataset.rows]
    schedule = DDPM().to(device)
    model = UNet(conditioned).to(device)
    prompts = captions(dataset.rows) if conditioned else None
    if conditioned:
        if not resume:
            prior = torch.load(base, map_location="cpu", weights_only=True)
            if transfer and (not prior.get("prompts") or prior.get("encoder") != REVISION):
                raise ValueError("Transfer requires a compatible text checkpoint")
            if not transfer and (prior["hashes"] != hashes or prior.get("prompts")):
                raise ValueError("Expected a matching unconditional checkpoint")
            missing, extra = model.load_state_dict(prior["ema"], strict=False)
            if extra or any(not name.startswith("text_") for name in missing):
                raise ValueError("Incompatible U-Net weights")
        context = tuple(a.to(device) for a in encode(prompts))
    if channels_last:
        model.to(memory_format=torch.channels_last)
        images = images.contiguous(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, fused=amp)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "latest.pt"
    start = 0
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("prompts") != prompts or (conditioned and state["encoder"] != REVISION):
            raise ValueError("Resume requires the same captions and model type")
        if state["config"] != asdict(config) or state["hashes"] != hashes:
            raise ValueError("Resume requires the original settings and training images")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start = state["step"]
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
    elif checkpoint.exists() or (output / "loss.csv").exists():
        raise FileExistsError("Use --resume or choose a new --output")
    if steps <= start or interval < 1:
        raise ValueError("Choose a later target step and positive interval")

    generator = torch.Generator(device=device).manual_seed(31415)
    target = torch.randn(images.shape, device=device, generator=generator)
    t = torch.linspace(0, 999, len(images), device=device).round().long()
    noisy = schedule.add_noise(images, t, target)
    print(device, len(dataset), "images", sum(p.numel() for p in model.parameters()), "parameters")
    clock = time.monotonic()

    @torch.no_grad()
    def evaluate(step):
        predictions = []
        for i in range(0, len(images), config.batch_size):
            batch = slice(i, min(i + config.batch_size, len(images)))
            features = tuple(a[batch] for a in context) if conditioned else None
            predictions.append(ema(noisy[batch], t[batch], features))
        prediction = torch.cat(predictions)
        error = (prediction - target).square().mean().item()
        print(f"step {step} fixed MSE {error:.7f} elapsed {time.monotonic()-clock:.1f}s", flush=True)
        with (output / "loss.csv").open("a", encoding="utf-8") as log:
            if step == 0:
                print("step,fixed_mse", file=log)
            print(f"{step},{error}", file=log)
        preview = ema
        count = 16
        if conditioned:
            ids = torch.linspace(0, len(images)-1, min(16, len(images))).long()
            count = len(ids)
            preview = guided(ema, tuple(torch.cat((a[ids], a[-1:])) for a in context), 1.5)
        render(preview, schedule, config.image_size, 123, output / f"step-{step:05d}.png",
               count=count, grid=grid if conditioned else 1)

    if start == 0:
        evaluate(0)
    step = start
    timing = time.monotonic()
    last = start
    while step < steps:
        indices = torch.randint(len(images), (config.batch_size,), device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            if conditioned:
                ids = indices + len(images) * torch.randint(2, indices.shape, device=device)
                ids = ids.masked_fill(torch.rand(indices.shape, device=device) < 0.1, -1)
                features = tuple(a[ids] for a in context)
                loss = schedule.training_loss(lambda x, ts: model(x, ts, features), images[indices])
            else:
                loss = schedule.training_loss(model, images[indices])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            if scaler.get_scale() < 1:
                raise RuntimeError("Repeated gradient overflow")
            continue
        step += 1
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), max(0.01, 2/(step+1)))
        if step % interval == 0 or step == steps:
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            rate = (step - last) * config.batch_size / (time.monotonic() - timing)
            print(f"{rate:.1f} training images/s", flush=True)
            if device.type == "cuda":
                print(f"Peak reserved {torch.cuda.max_memory_reserved()/2**20:.0f} MiB", flush=True)
            tmp = output / "latest.tmp"
            torch.save(dict(step=step, config=asdict(config), hashes=hashes, prompts=prompts,
                            grid=grid if conditioned else 1,
                            encoder=REVISION if conditioned else None,
                            model=model.state_dict(), ema=ema.state_dict(),
                            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                            cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None), tmp)
            tmp.replace(checkpoint)
            evaluate(step)
            timing = time.monotonic()
            last = step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--data", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--text", action="store_true")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--grid", type=int, default=4)
    parser.add_argument("--base", type=Path, default=Path("runs/phase4/latest.pt"))
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.transfer and (not args.text or args.resume or args.output is None):
        parser.error("Transfer requires --text and a fresh --output without --resume")
    output = args.output or Path("runs/phase5" if args.text else "runs/phase4")
    train(load_config(args.config), args.data, output, args.steps, args.interval, args.resume,
          args.text, args.base, args.transfer, args.channels_last, args.grid)
