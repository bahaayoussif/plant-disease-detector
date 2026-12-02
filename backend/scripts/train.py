"""Train on a folder-per-class dataset, for example PlantVillage.

    python scripts/train.py --data-dir /path/to/PlantVillage/color
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import vision  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--model-path", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "model.joblib")
    args = parser.parse_args()
    report = vision.train(args.data_dir, args.model_path)
    print(f"Trained on {report['images']} images, {len(report['classes'])} classes.")
    print(f"Cross-validated accuracy: {report['cv_accuracy']:.3f}")
    print(f"Saved model to {args.model_path}")
