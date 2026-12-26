"""Suy luận khi triển khai: chỉ cần numpy, OpenCV và ONNX Runtime (không cần PyTorch).

ảnh đường phố -> YOLOX tìm xe -> cắt từng xe -> phân mức ngập -> quyết định hoặc từ chối
"""
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .download import sha256

VEHICLES = {2: "ô tô", 3: "xe máy", 5: "xe buýt", 7: "xe tải"}


@dataclass
class Vehicle:
    kind: str
    box: list[int]
    det_score: float
    level: int | None
    confidence: float | None
    probs: list[float]
    supported: bool
    visible: bool
    accepted: bool


def expected_cost_level(probs: np.ndarray, under_cost: float) -> np.ndarray:
    """Chọn mức có chi phí kỳ vọng thấp nhất; báo thấp hơn thực tế bị phạt nặng hơn."""
    k = np.arange(probs.shape[-1])
    diff = k[:, None] - k[None, :]  # dòng: mức dự đoán, cột: mức thật
    cost = np.where(diff >= 0, diff, -under_cost * diff)
    return (probs @ cost.T).argmin(-1)


def apply_temperature(probs: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(np.clip(probs, 1e-8, 1)) / t
    p = np.exp(logp - logp.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.clip(hi - lo, 0, None).prod(1)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou]
    return keep


def session(path: Path, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class VehicleDetector:
    """YOLOX (Apache-2.0, học sẵn trên COCO). Tự giải mã lưới và NMS."""

    def __init__(self, path: Path, conf: float = 0.35, iou: float = 0.5):
        self.sess = session(path)
        self.input = self.sess.get_inputs()[0]
        self.size = self.input.shape[2]
        self.conf, self.iou = conf, iou
        grids, strides = [], []
        for s in (8, 16, 32):
            n = self.size // s
            yy, xx = np.mgrid[:n, :n]
            grids.append(np.stack([xx, yy], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def __call__(self, bgr: np.ndarray) -> list[tuple[int, float, np.ndarray]]:
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        rh, rw = max(1, round(h * r)), max(1, round(w * r))
        canvas[:rh, :rw] = cv2.resize(bgr, (rw, rh))
        blob = canvas.transpose(2, 0, 1)[None].astype(np.float32)  # YOLOX: BGR 0-255
        out = self.sess.run(None, {self.input.name: blob})[0][0]
        xy = (out[:, :2] + self.grid) * self.stride
        wh = np.exp(out[:, 2:4]) * self.stride
        ids = list(VEHICLES)
        cls = out[:, 4:5] * out[:, 5:][:, ids]
        best, score = cls.argmax(1), cls.max(1)
        ok = score > self.conf
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1)[ok] / r
        boxes = np.clip(boxes, 0, [w, h, w, h])
        best, score = best[ok], score[ok]
        # NMS chung mọi loại xe: một chiếc xe không bị đếm hai lần là ô tô và xe tải.
        return [(ids[best[i]], float(score[i]), boxes[i]) for i in nms(boxes, score, self.iou)]


def lower_part_visible(i: int, boxes: list, w: int, h: int) -> bool:
    """Xe bị cắt ở mép ảnh, hoặc bị xe khác che phần gầm, thì không thấy bánh và mép nước.

    Mô hình dễ tưởng nhầm chiếc xe như vậy là đang ngập sâu, nên không dùng nó để kết luận.
    """
    x1, y1, x2, y2 = boxes[i]
    if x1 <= 0.005 * w or x2 >= 0.995 * w or y2 >= 0.995 * h:
        return False
    for j, (a1, b1, a2, b2) in enumerate(boxes):
        in_front = j != i and b1 < y2 < b2  # cạnh đáy của xe này nằm trong khung của xe đứng trước
        if in_front and min(x2, a2) - max(x1, a1) > 0.6 * (x2 - x1):
            return False
    return True


def antialias_weights(src: int, dst: int) -> np.ndarray:
    """Ma trận thu nhỏ một chiều, giống bilinear có khử răng cưa của PyTorch."""
    scale = src / dst
    center = (np.arange(dst) + 0.5) * scale
    w = np.clip(1 - np.abs(np.arange(src) + 0.5 - center[:, None]) / scale, 0, None)
    return (w / w.sum(1, keepdims=True)).astype(np.float32)


def pad_box(box, w: int, h: int) -> list[int]:
    """Nới khung 10% mỗi phía như khi tạo dữ liệu train."""
    x1, y1, x2, y2 = box
    px, py = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
    return [int(max(0, x1 - px)), int(max(0, y1 - py)), int(min(w, x2 + px)), int(min(h, y2 + py))]


class FloodPipeline:
    CACHE = 256  # cỡ ảnh lưu sẵn khi train (prepare.SIZE)

    def __init__(self, models_dir: Path, *, enable_motorbike: bool = True):
        self.cfg = json.loads((models_dir / "deploy.json").read_text("utf-8"))
        self.detector = VehicleDetector(models_dir / self.cfg["detector"])
        self.classifier = session(models_dir / self.cfg["classifier"])
        self.shrink = antialias_weights(self.CACHE, self.cfg["size"])
        self.motorbike = None
        config = models_dir / "motorbike.json"
        if enable_motorbike and config.exists():
            self.bike_cfg = json.loads(config.read_text("utf-8"))
            path = models_dir / self.bike_cfg["classifier"]
            if path.is_file():
                if sha256(path) == self.bike_cfg["sha256"] and self.bike_cfg["size"] == self.cfg["size"]:
                    self.motorbike = session(path, threads=4)
                else:
                    logging.getLogger(__name__).warning("Mô hình xe máy không khớp cấu hình. Chỉ dùng ô tô.")

    @property
    def supported(self) -> list[str]:
        return ["ô tô", "xe máy"] if self.motorbike is not None else ["ô tô"]

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Đúng hai bước như khi train: về 256 rồi về 224. Thu thẳng về 224 làm mô hình đoán khác đi."""
        small = cv2.resize(crop_bgr, (self.CACHE, self.CACHE), interpolation=cv2.INTER_AREA)
        x = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32) / 255
        return self.shrink @ x @ self.shrink.T

    def classify(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        probs = [self.classifier.run(None, {"image": self.preprocess(c)[None]})[0][0] for c in crops_bgr]
        return apply_temperature(np.stack(probs), self.cfg["temperature"])

    def classify_motorbike(self, crop: np.ndarray) -> np.ndarray:
        """Cắt phần bánh trước khi thu nhỏ, đúng như load_crops khi huấn luyện."""
        top = int(crop.shape[0] * self.bike_cfg["wheel_top"])
        inputs = {"image": self.preprocess(crop)[None], "wheels": self.preprocess(crop[top:])[None]}
        return self.motorbike.run(None, inputs)[0][0]

    def __call__(self, bgr: np.ndarray, min_side: int = 40) -> dict:
        h, w = bgr.shape[:2]
        vehicles = []
        detections = self.detector(bgr)
        raw = [d[2] for d in detections]
        for i, (cls, score, (x1, y1, x2, y2)) in enumerate(detections):
            if min(x2 - x1, y2 - y1) < min_side:
                continue
            kind, box = VEHICLES[cls], pad_box((x1, y1, x2, y2), w, h)
            visible = lower_part_visible(i, raw, w, h)
            if kind not in self.supported:
                vehicles.append(Vehicle(kind, box, round(score, 3), None, None, [], False, visible, False))
                continue
            crop = bgr[box[1] : box[3], box[0] : box[2]]
            if kind == "xe máy":
                p = self.classify_motorbike(crop)
                level, threshold = int(p.argmax()), self.bike_cfg["min_confidence"]
            else:
                p = self.classify([crop])[0]
                level = int(expected_cost_level(p, self.cfg["under_cost"]))
                threshold = self.cfg["min_confidence"]
            confidence = float(p.max())
            accepted = visible and confidence >= threshold
            vehicles.append(Vehicle(kind, box, round(score, 3), level, round(confidence, 3),
                                    [round(float(v), 4) for v in p], True, visible, accepted))
        return self.decide(vehicles)

    @staticmethod
    def decide(vehicles: list[Vehicle]) -> dict:
        # Chỉ so sánh trong cùng thang đo. Trường level cũ luôn dành cho ô tô.
        levels = {}
        for v in vehicles:
            if v.accepted:
                levels[v.kind] = max(levels.get(v.kind, 0), v.level)
        if not vehicles:
            status = "no_vehicle"
        elif not any(v.supported for v in vehicles):
            status = "unsupported"
        elif not levels:
            status = "uncertain"
        else:
            status = "ok"
        return dict(status=status, level=levels.get("ô tô"), levels=levels, vehicles=[asdict(v) for v in vehicles])
