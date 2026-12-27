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
    assert body["levels"]["ô tô"] == 1
    assert len(body["vehicles"]) >= 2
    w, h = body["image_size"]
    for v in body["vehicles"]:
        x1, y1, x2, y2 = v["box"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
        if v["supported"]:
            assert len(v["probs"]) == (3 if v["kind"] == "xe máy" else 5)
            assert sum(v["probs"]) == pytest.approx(1, abs=1e-2)
        else:
            assert not v["accepted"] and not v["probs"] and v["level"] is None


def test_motorbike_only_uses_separate_scale(client):
    data = (ROOT / "web" / "samples" / "saigon-3.jpg").read_bytes()
    body = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")}).json()
    assert body["level"] is None
    if (ROOT / "models" / "motorbike_fp32.onnx").exists():
        assert "xe máy" in client.get("/health").json()["supported"]
        assert body["status"] == "ok" and body["levels"] == {"xe máy": 2}
        assert body["vehicles"][0]["accepted"] and len(body["vehicles"][0]["probs"]) == 3
    else:
        assert body["status"] == "unsupported" and not body["levels"]


def test_level_zero_belongs_to_one_bike_in_a_flooded_scene(client):
    data = (ROOT / "web" / "samples" / "saigon-2.jpg").read_bytes()
    body = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")}).json()
    accepted = [v for v in body["vehicles"] if v["accepted"]]
    assert body["level"] is None
    if "xe máy" in client.get("/health").json()["supported"]:
        assert body["levels"] == {"xe máy": 0}
        assert [(v["kind"], v["level"]) for v in accepted] == [("xe máy", 0)]
        assert len(body["vehicles"]) > len(accepted)
    else:
        assert not body["levels"] and not accepted


def test_blank_image_has_no_vehicle(client):
    import cv2
    import numpy as np

    png = cv2.imencode(".png", np.full((300, 400, 3), 127, np.uint8))[1].tobytes()
    assert client.post("/predict", files={"file": ("b.png", png)}).json()["status"] == "no_vehicle"


@pytest.mark.parametrize(("data", "code"), [(b"khong phai anh", 415), (b"", 415), (b"0" * (10 * 1024 * 1024 + 1), 413)])
def test_bad_uploads(client, data, code):
    assert client.post("/predict", files={"file": ("x", data)}).status_code == code
