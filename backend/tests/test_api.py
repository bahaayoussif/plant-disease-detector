import io

from fastapi.testclient import TestClient

from app import sample, vision
from app.main import app

client = TestClient(app)


def _png(diseased: bool) -> bytes:
    buf = io.BytesIO()
    sample.make_leaf(diseased, seed=4242).save(buf, format="PNG")
    return buf.getvalue()


def test_health_lists_classes():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert set(body["classes"]) == {"healthy", "diseased"}


def test_predict_diseased_leaf():
    res = client.post("/api/predict", files={"file": ("leaf.png", _png(True), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] == "diseased"
    assert body["lesion_percent"] > 1
    assert body["overlay_png_base64"]


def test_healthy_leaf_has_fewer_lesions():
    assert vision.lesion_percent(sample.make_leaf(False, 7)) < vision.lesion_percent(sample.make_leaf(True, 7))


def test_rejects_non_image():
    res = client.post("/api/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert res.status_code == 400
