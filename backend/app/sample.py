"""Synthetic leaf images so the project runs before you download PlantVillage."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def make_leaf(diseased: bool, seed: int, size: int = 96) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (size, size), (235, 235, 228))
    draw = ImageDraw.Draw(img)
    green = (int(rng.integers(30, 70)), int(rng.integers(120, 170)), int(rng.integers(40, 80)))
    m = int(rng.integers(8, 16))
    draw.ellipse([m, m // 2, size - m, size - m // 2], fill=green)
    draw.line([size // 2, m // 2, size // 2, size - m // 2], fill=(25, 90, 35), width=2)
    if diseased:
        for _ in range(int(rng.integers(4, 9))):
            x, y = (int(v) for v in rng.integers(size // 4, 3 * size // 4, size=2))
            r = int(rng.integers(3, 8))
            brown = (int(rng.integers(120, 170)), int(rng.integers(70, 100)), int(rng.integers(20, 45)))
            draw.ellipse([x - r, y - r, x + r, y + r], fill=brown)
    return img


def write_sample_dataset(out_dir: Path, per_class: int = 20) -> None:
    for name, diseased in (("healthy", False), ("diseased", True)):
        folder = out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            make_leaf(diseased, seed=i + (1000 if diseased else 0)).save(folder / f"{name}_{i:02d}.png")
