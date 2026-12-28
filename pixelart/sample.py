"""Generate pixel art from Gaussian noise with optional text guidance."""
import argparse
import math
from pathlib import Path

from PIL import Image
import torch
from torch.nn import functional as F

from .diffusion import DDPM
from .unet import UNet
from .palette import clean_icon
from .text import REVISION, encode, guided


@torch.inference_mode()
def sample(model, schedule, initial, steps=50, grid=1, progress=None):
    if not 2 <= steps <= schedule.steps:
        raise ValueError("Invalid number of DDIM steps")
    if grid < 1 or any(dim % grid for dim in initial.shape[-2:]):
        raise ValueError("Grid must divide both image dimensions")
    indices = torch.linspace(schedule.steps - 1, 0, steps).round().long().tolist()
    x = initial
    for i, index in enumerate(indices):
        t = torch.full((len(x),), index, device=x.device)
        eps = model(x, t)
        clean = schedule.predict_clean(x, t, eps)
        if grid > 1:
            clean = F.interpolate(F.avg_pool2d(clean, grid), scale_factor=grid, mode="nearest")
        clean = clean.clamp(-1, 1)
        if progress is not None:
            progress(i + 1, steps)
        if grid > 1:
            eps = (x - schedule.signal[index] * clean) / schedule.sigma[index]
        if index == 0:
            return clean
        prev = indices[i + 1]
        x = schedule.signal[prev] * clean + schedule.sigma[prev] * eps


def render(model, schedule, size, seed, output, count=16, steps=50, grid=1, clean=False):
    if count < 1:
        raise ValueError("Sample count must be positive")
    generator = torch.Generator().manual_seed(seed)
    initial = torch.randn(count, 3, size, size, generator=generator).to(schedule.signal.device)
    result = sample(model, schedule, initial, steps, grid)
    if not torch.isfinite(result).all():
        raise RuntimeError("Non-finite sample")
    if clean:
        result = clean_icon(result)
    pixels = ((result + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    cols = math.ceil(math.sqrt(count))
    pitch = size + 4
    grid = Image.new("RGB", (cols * pitch + 4, math.ceil(count / cols) * pitch + 4), "#101425")
    for i, rgb in enumerate(pixels):
        grid.paste(Image.fromarray(rgb), (4 + i % cols * pitch, 4 + i // cols * pitch))
    output.parent.mkdir(parents=True, exist_ok=True)
    if count == 1:
        Image.fromarray(pixels[0]).save(output)
        return
    grid.resize((grid.width * 2, grid.height * 2), Image.Resampling.NEAREST).save(output)


def load_model(path, device, conditioned):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if bool(state.get("prompts")) != conditioned:
        raise ValueError("Use a text checkpoint with --prompt and an unconditional one without it")
    if conditioned and state["encoder"] != REVISION:
        raise ValueError("Encoder revision mismatch")
    model = UNet(conditioned)
    model.load_state_dict(state["ema"])
    model.sample_grid = state.get("grid", 4 if conditioned else 1)
    return model.to(device).eval(), state["config"]["image_size"], state["step"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--clean-icon", action="store_true", help="Two-tone cleanup for solid icons")
    parser.add_argument("--guidance", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--grid", type=int, help="Block size, defaults to the checkpoint setting")
    args = parser.parse_args()
    conditioned = args.prompt is not None
    if args.count < 1 or not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("Use a positive count and finite nonnegative guidance")
    if conditioned and not args.prompt.strip():
        parser.error("Expected a nonempty prompt")
    root = Path("runs/phase5" if conditioned else "runs/phase4")
    output = args.output or root / "samples.png"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, size, step = load_model(args.checkpoint or root / "latest.pt", device, conditioned)
    if args.clean_icon and (not conditioned or (size, model.sample_grid) not in ((64, 2), (128, 4))):
        parser.error("--clean-icon requires a solid icon checkpoint")
    grid = args.grid if args.grid is not None else model.sample_grid
    if conditioned:
        context = encode([args.prompt.strip(), ""])
        expanded = tuple(torch.cat((a[:1].expand(args.count, -1, *a.shape[2:]), a[1:])).to(device)
                         for a in context)
        model = guided(model, expanded, args.guidance)
    render(model, DDPM().to(device), size, args.seed, output, args.count, args.steps, grid, args.clean_icon)
    print(f"Saved {output} from update {step}")


if __name__ == "__main__":
    main()
