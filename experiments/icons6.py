"""Build the Phase 6 compositional split from a pinned MIT-licensed icon archive."""
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from pixelart.dataset import build
from pixelart.icons import BACKGROUND
from pixelart.palette import COLORS

REV = "5fe05c9c81a3eb43448e820b4521307102c248e7"
PREFIX = f"pixel-icon-library-{REV}/"
ROOT = Path("data/icons6")


def examples(archive):
    folder = PREFIX + "icons/PNG/for-dark-mode/24px/solid/"
    files = sorted(n for n in archive.namelist() if n.startswith(folder) and n.endswith("-solid.png"))
    # Phase 5 used all four original colors for "book". Avoid that exact prompt overlap.
    files = [n for n in files if n != folder + "book-solid.png"]
    for i, filename in enumerate(files):
        slug = Path(filename).stem.removesuffix("-solid")
        family = slug.replace("-", " ").replace("exclaimation", "exclamation").replace("calender", "calendar")
        with archive.open(filename) as stream, Image.open(stream) as image:
            mask = image.convert("RGBA").getchannel("A")
        if mask.size != (24, 24) or mask.getextrema() != (0, 255):
            raise ValueError(filename)
        for j, (color, value) in enumerate(COLORS.items()):
            sprite = Image.new("RGB", (32, 32), BACKGROUND)
            sprite.paste(value, (4, 4, 28, 28), mask)
            yield sprite, dict(id=f"{slug}-{color}", family=family, color=color,
                               caption=f"a {color} {family}, solid pixel icon on a dark background",
                               split="val" if i % len(COLORS) == j else "train", policy="pair",
                               source=f"https://github.com/hackernoon/pixel-icon-library/blob/{REV}/"
                                      + filename.removeprefix(PREFIX),
                               license="MIT, Copyright (c) 2023 HackerNoon")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=(64, 128), type=int, default=64)
    size = parser.parse_args().size
    root = ROOT if size == 64 else Path("data/icons128")
    with ZipFile("data/source/icons.zip") as archive:
        notice = archive.read(PREFIX + "LICENSE")
        rows = build(root, size, source=examples(archive))
        (root / "LICENSE").write_bytes(notice)
    print(len(rows), "total,", sum(r["split"] == "train" for r in rows), "train")
