"""API + web demo:  uvicorn floodlevel.server:app --port 8000

Ảnh chỉ nằm trong bộ nhớ lúc xử lý, không ghi ra đĩa.
"""
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .pipeline import FloodPipeline

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("FLOOD_MODELS", ROOT / "models"))
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    state["pipeline"] = FloodPipeline(MODELS)
    yield
    state.clear()


app = FastAPI(title="Mức ngập đường phố", version="0.1.0", lifespan=lifespan)
app.mount("/samples", StaticFiles(directory=ROOT / "web" / "samples"), name="samples")


def decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ảnh lớn hơn 10 MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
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
