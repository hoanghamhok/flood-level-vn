"""Test đầu-cuối qua HTTP với mô hình ONNX thật."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not all((ROOT / "models" / f).exists() for f in ("deploy.json", "flood_fp32.onnx", "yolox_s.onnx")):
    pytest.skip("Chưa có mô hình đã xuất", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from floodlevel.server import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_page(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "ngập" in client.get("/").text


def test_predict_real_flood_photo(client):
    data = (ROOT / "web" / "samples" / "saigon-1.jpg").read_bytes()
    r = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")})
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ok" and body["level"] == 1
    assert len(body["vehicles"]) >= 2
    w, h = body["image_size"]
    for v in body["vehicles"]:
        x1, y1, x2, y2 = v["box"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        assert sum(v["probs"]) == pytest.approx(1, abs=1e-2)


def test_blank_image_has_no_vehicle(client):
    import cv2
    import numpy as np

    png = cv2.imencode(".png", np.full((300, 400, 3), 127, np.uint8))[1].tobytes()
    assert client.post("/predict", files={"file": ("b.png", png)}).json()["status"] == "no_vehicle"


@pytest.mark.parametrize(("data", "code"), [(b"khong phai anh", 415), (b"", 415), (b"0" * (10 * 1024 * 1024 + 1), 413)])
def test_bad_uploads(client, data, code):
    assert client.post("/predict", files={"file": ("x", data)}).status_code == code
