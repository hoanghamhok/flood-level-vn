"""Bước 5: thử trên ảnh ngập thật ở Hà Nội và TP.HCM (Wikimedia Commons).

Nhãn trong data/external/labels.csv là NHÃN NHÁP, cần người kiểm tra lại. Số lượng nhỏ,
nên chỉ dùng để phát hiện vấn đề, không dùng để công bố độ chính xác.
"""
import json

import cv2
import pandas as pd

from .metrics import summarize
from .paths import MODELS, REPORTS, ROOT
from .pipeline import FloodPipeline, expected_cost_level

EXT = ROOT / "data" / "external"


def main() -> None:
    df = pd.read_csv(EXT / "labels.csv")
    pipe = FloodPipeline(MODELS)
    crops = []
    for r in df.itertuples():
        img = cv2.imread(str(EXT / "images" / r.file))
        crops.append(img[r.y1 : r.y2, r.x1 : r.x2])
    probs = pipe.classify(crops)
    df["pred"], df["careful"] = probs.argmax(1), expected_cost_level(probs, pipe.cfg["under_cost"])
    df["confidence"] = probs.max(1).round(3)
    df["answered"] = df.confidence >= pipe.cfg["min_confidence"]
    out = {}
    for name, part in [("all", df), *df.groupby("kind")]:
        kept = part[part.answered]
        out[name] = dict(argmax=summarize(part.level, part.pred), careful=summarize(part.level, part.careful),
                         answered=len(kept),
                         answered_careful=summarize(kept.level, kept.careful) if len(kept) else None)
    df.to_csv(REPORTS / "external_predictions.csv", index=False)
    (REPORTS / "external.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    print(df[["file", "kind", "level", "pred", "careful", "confidence"]].to_string())
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
