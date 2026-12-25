"""Trang duyệt nhãn, chỉ mở trên máy này.

python -m floodlevel.review                          ảnh Việt Nam
python -m floodlevel.review --folder data/motorbike  ảnh xe máy mới gom

Quyết định của người duyệt nằm ở cột `review` trong labels.csv: 0-4, "skip" (không thấy rõ) hoặc trống (chưa duyệt).
Cột `level` là nhãn nháp ban đầu và không bao giờ bị sửa.
"""
import argparse
import csv
import os
import threading
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .paths import ROOT

EXT = ROOT / "data" / "external"


class Review(BaseModel):
    review: Literal["", "0", "1", "2", "3", "4", "skip"]


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return [{**r, "review": r.get("review") or ""} for r in csv.DictReader(f)]


def write_rows(path: Path, rows: list[dict]) -> None:
    """Ghi ra file tạm rồi thay thế, để tắt máy giữa chừng cũng không hỏng file nhãn."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def create_app(folder: Path = EXT) -> FastAPI:
    app, labels, lock = FastAPI(title="Duyệt nhãn"), folder / "labels.csv", threading.Lock()

    @app.get("/")
    def page():
        return FileResponse(ROOT / "web" / "review.html")

    @app.get("/items")
    def items():
        return read_rows(labels)

    @app.put("/items/{i}")
    def save(i: int, body: Review):
        with lock:
            rows = read_rows(labels)
            if not 0 <= i < len(rows):
                raise HTTPException(404, "Không có xe này")
            rows[i]["review"] = body.review
            write_rows(labels, rows)
            return rows[i]

    app.mount("/images", StaticFiles(directory=folder / "images", check_dir=False))
    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=EXT)
    uvicorn.run(create_app(p.parse_args().folder.resolve()), host="127.0.0.1", port=8001)
