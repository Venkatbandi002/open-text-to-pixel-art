"""Optional two-tone cleanup for the Phase 6 solid icon palette."""
import torch
from PIL import ImageColor

from .icons import BACKGROUND

COLORS = dict(red="#fa4757", blue="#438dfa", green="#2bc67c",
              purple="#bb66fa", yellow="#ffdf52", orange="#ff8b35")


def clean_icon(images):
    """Estimate a single foreground ink per image without reading prompts or references."""
    palette = images.new_tensor([ImageColor.getrgb(c) for c in [BACKGROUND, *COLORS.values()]])
    palette = palette / 127.5 - 1
    pixels = images.flatten(2).transpose(1, 2).contiguous()
    labels = torch.cdist(pixels, palette).argmin(2)
    votes = torch.stack([(labels == i).sum(1) for i in range(1, len(palette))], dim=1)
    ink = palette[1 + votes.argmax(1), :, None, None]
    bg = palette[0, :, None, None]
    foreground = (images - ink).square().sum(1, keepdim=True) < (images - bg).square().sum(1, keepdim=True)
    return torch.where(foreground, ink, bg)
