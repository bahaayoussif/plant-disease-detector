"""Regenerate the synthetic sample images in data/sample."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import sample  # noqa: E402

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "sample"
    sample.write_sample_dataset(out)
    print(f"Wrote sample images to {out}")
