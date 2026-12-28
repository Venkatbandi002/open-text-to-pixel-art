"""Validated experiment settings shared by project commands."""
import json
import math
from dataclasses import dataclass
from pathlib import Path

BASE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "base.json"
DEVICES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class Config:
    seed: int
    device: str
    image_size: int
    batch_size: int
    learning_rate: float
    mixed_precision: bool

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        if type(self.image_size) is not int or self.image_size not in (64, 128):
            raise ValueError("image_size must be 64 or 128")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        lr = self.learning_rate
        if type(lr) not in (int, float) or not 0 < lr < math.inf:
            raise ValueError("learning_rate must be positive and finite")
        if type(self.mixed_precision) is not bool:
            raise ValueError("mixed_precision must be true or false")


def load_config(path: Path = BASE_CONFIG) -> Config:
    settings = json.loads(path.read_text(encoding="utf-8-sig"))
    try:
        return Config(**settings)
    except TypeError as exc:
        raise ValueError(f"Invalid settings in {path}: {exc}") from exc
