"""Test tải file bằng một máy chủ nhỏ trên máy, không cần mạng."""
import hashlib
import http.server
import json
import sys
import threading

import pytest

from floodlevel import download
from floodlevel.download import fetch

DATA = bytes(range(256)) * 4000
GOOD = hashlib.sha256(DATA).hexdigest()


@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("car_only", [False, True])
def test_download_models(monkeypatch, train, car_only):
    args = ["download"]
    if train:
        args.append("--train")
    if car_only:
        args.append("--car-only")
    monkeypatch.setattr(sys, "argv", args)
    calls = []

    def record(url, path, digest):
        calls.append((path.relative_to(download.ROOT).as_posix(), url, digest))
        return "đã tải"

    monkeypatch.setattr(download, "fetch", record)
    assert download.main() == 0
    config = json.loads((download.ROOT / "models/motorbike.json").read_text("utf-8"))
    filename = config["classifier"]
    url = f"https://github.com/hoanghamhok/flood-level-vn/releases/download/motorbike-v1/{filename}"
    bike = (f"models/{filename}", url, config["sha256"])
    assert calls == download.CAR_DEMO + ([] if car_only else [bike]) + (download.TRAIN if train else [])


@pytest.fixture
def server():
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
            seen.append(start)
            self.send_response(206 if start else 200)
            self.end_headers()
            self.wfile.write(DATA[start:])

        def log_message(self, *args):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}/f", seen
    s.shutdown()


def test_download_then_skip(server, tmp_path):
    url, seen = server
    path = tmp_path / "new" / "f.bin"
    assert fetch(url, path, GOOD) == "đã tải" and path.read_bytes() == DATA
    assert fetch(url, path, GOOD) == "đã có" and seen == [0]


def test_resume_after_interruption(server, tmp_path):
    url, seen = server
    (tmp_path / "f.bin.part").write_bytes(DATA[:1000])
    fetch(url, tmp_path / "f.bin", GOOD)
    assert (tmp_path / "f.bin").read_bytes() == DATA and seen == [1000]


def test_corrupt_download_is_rejected(server, tmp_path):
    with pytest.raises(ValueError):
        fetch(server[0], tmp_path / "f.bin", "0" * 64, tries=1)
    assert list(tmp_path.iterdir()) == []


def test_own_file_is_not_overwritten(server, tmp_path):
    (tmp_path / "f.bin").write_bytes(b"mine")
    assert "GIỮ NGUYÊN" in fetch(server[0], tmp_path / "f.bin", GOOD)
    assert (tmp_path / "f.bin").read_bytes() == b"mine"
