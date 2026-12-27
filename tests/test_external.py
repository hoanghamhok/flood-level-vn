"""Kiểm tra báo cáo Việt Nam qua cùng API với web, không cần trọng số mô hình."""
import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from floodlevel import external, server
from floodlevel.pipeline import FloodPipeline, Vehicle


def label(x, kind="ô tô", review="1"):
    return dict(file="a.png", kind=kind, x1=x, y1=0, x2=x + 30, y2=30, level=0, review=review)


def test_match_boxes_uses_kind_and_pairs_each_vehicle_only_once():
    labels = [label(0), label(8), label(0, "xe máy"), label(60)]
    vehicles = [{"kind": "ô tô", "box": [2, 0, 32, 30]}, {"kind": "ô tô", "box": [0, 0, 21, 30]}]
    # Xe đầu khớp cả hai khung, xe sau chỉ khớp khung thứ nhất.
    matches = external.match_boxes(labels, vehicles)
    assert {i: j for i, (j, _) in matches.items()} == {0: 1, 1: 0}
    assert matches[0][1] == pytest.approx(0.7)
    assert external.match_boxes(labels, []) == {}


def test_whole_images_and_only_reviewed_vehicles_are_scored(tmp_path, monkeypatch):
    images = tmp_path / "images"
    images.mkdir()
    for name, value in [("a.png", 1), ("no-label.png", 0)]:
        image = np.full((100, 300, 3), value, np.uint8)
        (images / name).write_bytes(cv2.imencode(".png", image)[1].tobytes())
    pd.DataFrame([
        label(0, "xe máy", "4"), label(30, review="4"), label(60), label(90),
        label(120), label(150, review="skip"), label(180, review=""), label(210, "xe máy"),
    ]).to_csv(tmp_path / "labels.csv", index=False)

    def predict(img):
        assert img.shape == (100, 300, 3)
        if not img.any():
            return FloodPipeline.decide([])
        return FloodPipeline.decide([
            Vehicle("ô tô", [30, 0, 60, 30], 1, 3, 0.91, [], True, True, True),
            Vehicle("xe máy", [0, 0, 30, 30], 1, 2, 0.9, [], True, True, True),
            Vehicle("ô tô", [60, 0, 90, 30], 1, 0, 0.99, [], True, False, False),
            Vehicle("ô tô", [90, 0, 120, 30], 1, 1, 0.80, [], True, True, False),
            Vehicle("ô tô", [150, 0, 180, 30], 1, 0, 0.96, [], True, True, True),
            Vehicle("ô tô", [180, 0, 210, 30], 1, 2, 0.97, [], True, True, True),
            Vehicle("xe máy", [210, 0, 240, 30], 1, 2, 0.88, [], True, True, True),
        ])

    predict.cfg = {"version": "test"}
    predict.supported = ["ô tô", "xe máy"]
    monkeypatch.setitem(server.state, "pipeline", predict)
    report, rows = external.evaluate(TestClient(server.app), tmp_path)
    assert report["image_status"] == {"ok": 1, "no_vehicle": 1}
    assert report["detections"] == 7 and report["answers_without_review"] == 2
    assert report["all"]["reviewed"] == 6 and report["all"]["answered"] == 3
    assert report["all"]["coverage"] == 0.5
    assert report["all"]["accuracy_when_answered"] == pytest.approx(1 / 3)
    assert report["ô tô"]["underestimated"] == 1 and report["xe máy"]["overestimated"] == 1
    assert rows.level.tolist() == [2, 4, 1, 1, 1, 1]
    assert rows.vehicle_id.iloc[:2].tolist() == [2, 1]
    assert rows.outcome.tolist() == [
        "correct", "underestimated", "occluded_or_cropped", "uncertain", "unmatched", "overestimated",
    ]
    assert rows.loc[~rows.answered, "pred"].isna().all()


def test_unavailable_model_is_not_a_wrong_answer():
    result = external.outcome({"supported": False, "accepted": False, "level": None}, 2)
    stats = external.summary(pd.DataFrame([{"outcome": result, "answered": False}]))
    assert stats["unanswered"]["unsupported"] == 1
    assert stats["coverage"] == 0 and stats["accuracy_when_answered"] is None


def test_missing_reviewed_image_stops_the_report(tmp_path):
    (tmp_path / "images").mkdir()
    pd.DataFrame([label(0)]).to_csv(tmp_path / "labels.csv", index=False)
    with pytest.raises(FileNotFoundError, match="a.png"):
        external.evaluate(None, tmp_path)
