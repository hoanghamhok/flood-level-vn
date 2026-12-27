"""Test máy chủ khi không có file mô hình: dùng mô hình giả, nên chạy được cả trên CI."""
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from floodlevel import server
from floodlevel.pipeline import FloodPipeline, Vehicle

ROOT = Path(__file__).resolve().parents[1]


class FakePipeline:
    cfg = {"version": "giả"}
    supported = ["ô tô", "xe máy"]

    def __init__(self, folder):
        pass

    def __call__(self, img):
        bike = Vehicle("xe máy", [0, 0, 9, 9], 0.9, 2, 0.95, [0.01, 0.04, 0.95], True, True, True)
        truck = Vehicle("xe tải", [0, 0, 9, 9], 0.9, None, None, [], False, True, False)
        return FloodPipeline.decide([bike, truck] if img.any() else [])


@pytest.fixture
def client(monkeypatch, tmp_path):
    for name in ("deploy.json", "flood_fp32.onnx", "yolox_s.onnx"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(server, "MODELS", tmp_path)
    monkeypatch.setattr(server, "FloodPipeline", FakePipeline)
    with TestClient(server.app) as c:
        yield c


def png(img) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def huge_png(side: int) -> bytes:
    """Ảnh PNG 1 bit toàn màu đen: file rất nhỏ nhưng giải nén ra side x side điểm ảnh."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    head = struct.pack(">IIBBBBB", side, side, 1, 0, 0, 0, 0)
    pixels = zlib.compress(bytes((side // 8 + 1) * side), 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


def test_health_and_static_pages(client):
    assert client.get("/health").json() == {"status": "ok", "model": "giả", "supported": ["ô tô", "xe máy"]}
    assert client.get("/").headers["content-type"].startswith("text/html")
    assert client.get("/samples/saigon-1.jpg").status_code == 200


def test_predict_keeps_the_two_scales_apart(client):
    body = client.post("/predict", files={"file": ("a.png", png(np.full((30, 40, 3), 200, np.uint8)))}).json()
    assert body["status"] == "ok" and body["level"] is None and body["levels"] == {"xe máy": 2}
    assert body["image_size"] == [40, 30] and body["latency_ms"] >= 0
    assert body["vehicles"][1]["kind"] == "xe tải" and body["vehicles"][1]["level"] is None


def test_no_vehicle(client):
    body = client.post("/predict", files={"file": ("a.png", png(np.zeros((30, 40, 3), np.uint8)))}).json()
    assert body["status"] == "no_vehicle" and body["levels"] == {}


@pytest.mark.parametrize(("data", "code"), [(b"khong phai anh", 415), (b"", 415), (b"\xff\xd8\xff" + b"0" * 50, 415),
                                            (b"0" * (server.MAX_BYTES + 1), 413)])
def test_bad_uploads(client, data, code):
    r = client.post("/predict", files={"file": ("x", data)})
    assert r.status_code == code and isinstance(r.json()["detail"], str)


def test_missing_file_field(client):
    assert client.post("/predict").status_code == 422


def test_huge_image_is_refused_before_decoding(tmp_path):
    """Chạy trong tiến trình riêng vì OpenCV chỉ đọc giới hạn lúc được nạp."""
    file = tmp_path / "huge.png"
    file.write_bytes(huge_png(9000))
    assert file.stat().st_size < 100_000
    code = ("import sys; from fastapi import HTTPException; from floodlevel import server\n"
            "real = server.cv2.imdecode\n"
            "def spy(*a):\n    img = real(*a)\n    assert img is None, 'da giai nen ca anh'\n    return img\n"
            "server.cv2.imdecode = spy\n"
            "try: server.decode(open(sys.argv[1], 'rb').read())\n"
            "except HTTPException as e: print(e.status_code)")
    r = subprocess.run([sys.executable, "-c", code, str(file)], cwd=ROOT, capture_output=True, text=True)
    assert r.stdout.strip() == "413", r.stderr


def test_missing_models_say_what_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "MODELS", tmp_path)
    with pytest.raises(RuntimeError, match="floodlevel.download"), TestClient(server.app):
        pass
