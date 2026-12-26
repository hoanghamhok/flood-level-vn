"""Theo dõi xe qua các khung hình (IoU tracking) và làm mượt mức ngập theo thời gian.

python -m floodlevel.video vao.mp4 ra.mp4
"""
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .paths import MODELS
from .pipeline import FloodPipeline


def iou(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


@dataclass
class Track:
    id: int
    box: list
    probs: deque = field(default_factory=lambda: deque(maxlen=10))
    missed: int = 0

    @property
    def level(self) -> int:
        """Lấy trung bình xác suất 10 lần thấy gần nhất nên không nhảy mức liên tục."""
        return int(np.mean(self.probs, 0).argmax())

    def label(self, min_confidence: float) -> str:
        sure = np.mean(self.probs, 0).max() >= min_confidence
        return f"#{self.id} muc {self.level}" if sure else f"#{self.id} khong ro"


class Tracker:
    def __init__(self, min_iou: float = 0.3, max_missed: int = 5):
        self.min_iou, self.max_missed = min_iou, max_missed
        self.tracks: list[Track] = []
        self.next_id = 1

    def update(self, detections: list[tuple[list, list]]) -> list[Track]:
        """detections: danh sách (khung, xác suất). Ghép tham lam theo IoU giảm dần."""
        pairs = sorted(((iou(t.box, box), ti, di) for ti, t in enumerate(self.tracks)
                        for di, (box, _) in enumerate(detections)), reverse=True)
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < self.min_iou or ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            t = self.tracks[ti]
            t.box, t.missed = detections[di][0], 0
            t.probs.append(detections[di][1])
        for ti, t in enumerate(self.tracks):
            t.missed += ti not in used_t
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        for di, (box, probs) in enumerate(detections):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, box, deque([probs], maxlen=10)))
                self.next_id += 1
        return [t for t in self.tracks if t.missed == 0]


def main(src: str, dst: str, every: int = 3) -> None:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video: {src}")
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS) or 25, size)
    pipeline, tracker, active, n = FloodPipeline(Path(MODELS), enable_motorbike=False), Tracker(), [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % every == 0:
            # Tracker này chỉ làm mượt xác suất trên thang 5 mức của ô tô.
            usable = [v for v in pipeline(frame)["vehicles"] if v["supported"] and v["visible"]]
            active = tracker.update([(v["box"], v["probs"]) for v in usable])
        for t in active:
            x1, y1, x2, y2 = t.box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (30, 110, 220), 2)
            text = t.label(pipeline.cfg["min_confidence"])
            cv2.putText(frame, text, (x1, max(18, y1 - 6)), 0, 0.6, (30, 110, 220), 2)
        out.write(frame)
        n += 1
    cap.release()
    out.release()
    print(f"{n} khung hình, {tracker.next_id - 1} lượt ô tô -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
