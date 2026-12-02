"""FastAPI service: upload a leaf photo, get a label and a lesion overlay."""
from __future__ import annotations

import io
import os
from pathlib import Path

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from . import sample, vision

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data" / "sample"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))

app = FastAPI(title="Plant Disease Detector")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
_state: dict = {}


def get_model():
    """Load the saved model, training one on the sample data on first use."""
    if "model" not in _state:
        if not MODEL_PATH.exists():
            if not DATA_DIR.exists():
                sample.write_sample_dataset(DATA_DIR)
            _state["training"] = vision.train(DATA_DIR, MODEL_PATH)
        _state["model"] = joblib.load(MODEL_PATH)
    return _state["model"]


@app.get("/api/health")
def health():
    model = get_model()
    return {"status": "ok", "classes": list(model.classes_), "data_dir": str(DATA_DIR)}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read()))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="That file is not a readable image.")
    return vision.predict(get_model(), img)
