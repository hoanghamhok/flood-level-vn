"""Kiểm tra bản demo trên ảnh gốc tại Hà Nội và TP.HCM (Wikimedia Commons).

Chỉ chấm xe có người duyệt nhãn. Tập nhỏ và không gán nhãn mọi xe trong ảnh.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from .paths import REPORTS, ROOT

EXT = ROOT / "data" / "external"
MIN_IOU = 0.5


def final_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Dùng nhãn đã duyệt nếu có, bỏ xe bị đánh dấu "không thấy rõ", còn lại dùng nhãn nháp."""
    review = df["review"].fillna("").astype(str) if "review" in df else pd.Series("", index=df.index)
    df = df.assign(draft=df.level, reviewed=review.isin(list("01234")))
    df["level"] = df.level.where(~df.reviewed, pd.to_numeric(review, errors="coerce")).astype(int)
    return df[review != "skip"].reset_index(drop=True)


def match_boxes(labels: list[dict], vehicles: list[dict]) -> dict[int, tuple[int, float]]:
    """Ghép một-một theo loại và vị trí, không nhìn mức ngập hoặc điểm mô hình."""
    if not labels or not vehicles:
        return {}
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    from .video import iou

    overlaps = np.zeros((len(labels), len(vehicles)))
    for i, row in enumerate(labels):
        box = [row[k] for k in ("x1", "y1", "x2", "y2")]
        for j, vehicle in enumerate(vehicles):
            if row["kind"] == vehicle["kind"]:
                overlaps[i, j] = iou(box, vehicle["box"])
    # Tối đa số cặp hợp lệ trước, rồi mới tối đa tổng IoU giữa các cặp đó.
    weights = np.where(overlaps >= MIN_IOU, min(overlaps.shape) + 1 + overlaps, 0)
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return {int(i): (int(j), float(overlaps[i, j])) for i, j in zip(rows, cols, strict=True) if weights[i, j]}


def outcome(vehicle: dict | None, level: int) -> str:
    if vehicle is None:
        return "unmatched"
    if not vehicle["supported"]:
        return "unsupported"
    if not vehicle["accepted"]:
        return "uncertain" if vehicle["visible"] else "occluded_or_cropped"
    if vehicle["level"] == level:
        return "correct"
    return "underestimated" if vehicle["level"] < level else "overestimated"


def summary(rows: pd.DataFrame) -> dict:
    counts = Counter(rows.outcome)
    answered = int(rows.answered.sum())
    return {
        "reviewed": len(rows), "answered": answered, "correct": counts["correct"],
        "underestimated": counts["underestimated"], "overestimated": counts["overestimated"],
        "coverage": answered / len(rows) if len(rows) else None,
        "accuracy_when_answered": counts["correct"] / answered if answered else None,
        "unanswered": {k: counts[k] for k in ("uncertain", "occluded_or_cropped", "unsupported", "unmatched")},
    }


def evaluate(client, folder: Path) -> tuple[dict, pd.DataFrame]:
    labels = final_labels(pd.read_csv(folder / "labels.csv", dtype={"review": str}))
    labels = labels[labels.reviewed].copy()
    if labels.empty:
        raise ValueError("Chưa có xe nào được duyệt nhãn.")
    # Quy đổi nhãn xe máy cũ 2, 3, 4 sang mức 2. Ô tô giữ nguyên thang 0–4.
    bikes = labels.kind == "xe máy"
    labels.loc[bikes, "level"] = labels.loc[bikes, "level"].clip(upper=2)
    images = sorted(p for p in (folder / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    missing = set(labels.file) - {p.name for p in images}
    if missing:
        raise FileNotFoundError(f"Thiếu ảnh đã duyệt: {sorted(missing)}")

    health = client.get("/health").raise_for_status().json()
    statuses = Counter()
    rows = []
    detected = answered = 0
    for path in images:
        response = client.post("/predict", files={"file": (path.name, path.read_bytes())})
        response.raise_for_status()
        result = response.json()
        statuses[result["status"]] += 1
        vehicles = result["vehicles"]
        detected += len(vehicles)
        answered += sum(v["accepted"] for v in vehicles)
        refs = labels[labels.file == path.name].to_dict("records")
        matches = match_boxes(refs, vehicles)
        for i, row in enumerate(refs):
            j, overlap = matches.get(i, (None, None))
            v = vehicles[j] if j is not None else None
            accepted = v is not None and v["accepted"]
            rows.append({
                **row, "vehicle_id": j + 1 if j is not None else None, "iou": overlap,
                "answered": accepted, "pred": v["level"] if accepted else None,
                "confidence": v["confidence"] if v else None, "outcome": outcome(v, row["level"]),
            })

    df = pd.DataFrame(rows).astype({"vehicle_id": "Int64", "pred": "Int64"})
    report = {
        "supported": health["supported"], "min_iou": MIN_IOU,
        "images": len(images), "image_status": dict(statuses),
        "detections": detected, "answered_detections": answered,
        "detections_without_review": detected - int(df.vehicle_id.count()),
        "answers_without_review": answered - int(df.answered.sum()),
        "all": summary(df),
    }
    for kind, part in df.groupby("kind"):
        report[kind] = summary(part)
    return report, df


def main() -> None:
    from fastapi.testclient import TestClient

    from .server import app

    with TestClient(app) as client:
        report, predictions = evaluate(client, EXT)
    REPORTS.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(REPORTS / "external_predictions.csv", index=False, lineterminator="\n")
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (REPORTS / "external.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
