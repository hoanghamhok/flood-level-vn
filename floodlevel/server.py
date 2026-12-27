"""API + web demo:  uvicorn floodlevel.server:app --port 8000

Không lưu lại ảnh. Ảnh trên 1 MB có thể nằm trong file tạm lúc xử lý, xong là tự xóa.
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

MAX_PIXELS = 40_000_000
# OpenCV đọc giới hạn này đúng một lần khi được nạp, nên phải đặt trước `import cv2`. Nhờ vậy ảnh nén nhỏ nhưng có
# hàng trăm triệu điểm ảnh bị từ chối ngay ở phần đầu file, trước khi giải nén ra vài GB.
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_PIXELS))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from .pipeline import FloodPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("FLOOD_MODELS", ROOT / "models"))
MAX_BYTES = 10 * 1024 * 1024
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    missing = [f for f in ("deploy.json", "flood_fp32.onnx", "yolox_s.onnx") if not (MODELS / f).is_file()]
    if missing:
        raise RuntimeError(f"Thiếu file mô hình trong {MODELS}: {', '.join(missing)}. "
                           "Hãy chạy: python -m floodlevel.download")
    state["pipeline"] = FloodPipeline(MODELS)
    yield
    state.clear()


app = FastAPI(title="Mức ngập đường phố", version="0.1.0", lifespan=lifespan)
app.mount("/samples", StaticFiles(directory=ROOT / "web" / "samples"), name="samples")


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10 MB.")
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error as e:
        if "pixels" in str(e).lower() or "CV_IO_MAX" in str(e):
            raise HTTPException(413, "Ảnh có độ phân giải quá lớn.") from None
        img = None
    if img is None:
        raise HTTPException(415, "Không đọc được file này. Hãy gửi ảnh JPG, PNG hoặc WebP.")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "Ảnh có độ phân giải quá lớn.")
    return img


@app.get("/health")
def health() -> dict:
    pipe = state["pipeline"]
    return {"status": "ok", "model": pipe.cfg["version"], "supported": pipe.supported}


@app.post("/predict")
async def predict(file: UploadFile) -> dict:
    img = decode(await file.read(MAX_BYTES + 1))
    start = time.perf_counter()
    result = await run_in_threadpool(state["pipeline"], img)
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    result["image_size"] = [img.shape[1], img.shape[0]]
    return result


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(ROOT / "web" / "index.html")
