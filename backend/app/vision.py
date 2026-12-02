"""Image features, lesion segmentation and model training for leaf photos.

The classifier is a random forest on colour histograms: small, fast and good
enough to demonstrate the full pipeline. Swap `build_model` for a CNN when you
train on the full PlantVillage dataset with a GPU.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

SIZE = 96
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def _hsv(img: Image.Image) -> np.ndarray:
    """Return an (H, W, 3) float array with hue in degrees, s and v in 0..1."""
    arr = np.asarray(img.convert("RGB").resize((SIZE, SIZE)).convert("HSV"), dtype=np.float32)
    arr[..., 0] *= 360.0 / 255.0
    arr[..., 1:] /= 255.0
    return arr


def leaf_and_lesion_masks(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Leaf = saturated, not-too-dark pixels. Lesion = leaf pixels that are not green."""
    hsv = _hsv(img)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    leaf = (sat > 0.2) & (val > 0.15)
    green = (hue > 60) & (hue < 170)
    return leaf, leaf & ~green


def lesion_percent(img: Image.Image) -> float:
    leaf, lesion = leaf_and_lesion_masks(img)
    return float(100.0 * lesion.sum() / max(leaf.sum(), 1))


def features(img: Image.Image) -> np.ndarray:
    hsv = _hsv(img)
    leaf, lesion = leaf_and_lesion_masks(img)
    h_hist = np.histogram(hsv[..., 0], bins=12, range=(0, 360))[0]
    s_hist = np.histogram(hsv[..., 1], bins=6, range=(0, 1))[0]
    v_hist = np.histogram(hsv[..., 2], bins=6, range=(0, 1))[0]
    hist = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float32) / (SIZE * SIZE)
    extra = np.array([leaf.mean(), lesion.sum() / max(leaf.sum(), 1)], dtype=np.float32)
    return np.concatenate([hist, extra])


def overlay_png_base64(img: Image.Image) -> str:
    """Original image with lesion pixels tinted red, as a base64 PNG."""
    base = np.asarray(img.convert("RGB").resize((SIZE, SIZE)), dtype=np.float32)
    _, lesion = leaf_and_lesion_masks(img)
    base[lesion] = 0.45 * base[lesion] + 0.55 * np.array([230, 40, 40], dtype=np.float32)
    out = Image.fromarray(base.astype(np.uint8)).resize((SIZE * 3, SIZE * 3), Image.NEAREST)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def load_dataset(data_dir: Path) -> tuple[np.ndarray, list[str]]:
    """Read a folder-per-class dataset (the PlantVillage layout)."""
    X, y = [], []
    for class_dir in sorted(p for p in Path(data_dir).iterdir() if p.is_dir()):
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                with Image.open(path) as img:
                    X.append(features(img))
                y.append(class_dir.name)
    if not X:
        raise ValueError(f"No images found under {data_dir}")
    return np.vstack(X), y


def build_model() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=0)


def train(data_dir: Path, model_path: Path) -> dict:
    X, y = load_dataset(data_dir)
    model = build_model()
    folds = min(5, min(y.count(c) for c in set(y)))
    cv = float(cross_val_score(model, X, y, cv=folds).mean()) if folds >= 2 else float("nan")
    model.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return {"images": len(y), "classes": sorted(set(y)), "cv_accuracy": cv}


def predict(model, img: Image.Image) -> dict:
    probs = model.predict_proba(features(img).reshape(1, -1))[0]
    ranked = sorted(zip(model.classes_, probs), key=lambda t: -t[1])
    return {
        "label": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "probabilities": [{"label": c, "probability": float(p)} for c, p in ranked],
        "lesion_percent": lesion_percent(img),
        "overlay_png_base64": overlay_png_base64(img),
    }
