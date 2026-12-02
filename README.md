# Plant Disease Detector

**Portfolio role:** Data Scientist

Upload a leaf photo. The service labels it, reports how much of the leaf shows lesions, and returns the photo with suspected lesions tinted red.

Stack: Python, FastAPI, React (Vite).

## Run it

Backend (Python 3.10+):

```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend (Node 18+), in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server forwards `/api` calls to the backend on port 8000.
Interactive API docs are at http://localhost:8000/docs.

Tests:

```bash
cd backend && pytest
```

## Run it with Docker

```bash
docker compose up --build
```

Open http://localhost:8080 (API docs at http://localhost:8000/docs). The
Docker files were written carefully but could not be built in the environment
that produced this project, so treat the first build as a test.

## How it works

- `app/vision.py`: colour-histogram features, a random forest classifier, and a colour-threshold lesion mask.
- `app/main.py`: `POST /api/predict` (image upload), `GET /api/health`.
- `app/sample.py`: generates the synthetic leaves in `backend/data/sample/`.

## Use real data

The project runs immediately on a small bundled sample. To switch to real data:

Download **PlantVillage** (Kaggle). It is one folder per class, which is the layout the trainer expects.

```bash
cd backend
python scripts/train.py --data-dir /path/to/PlantVillage/color
uvicorn app.main:app --reload
```

## What is real and what is not

- Out of the box the model is trained on **synthetic drawings of leaves** with two classes (healthy, diseased). Its accuracy on them says nothing about real photos.
- The lesion overlay is a colour rule (non-green pixels on the leaf), not a trained segmentation model. It will misfire on yellow or red leaves.
- For portfolio-grade results, train on PlantVillage and replace `build_model` with a CNN; report the cross-validated accuracy the trainer prints.
