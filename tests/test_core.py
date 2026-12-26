"""Test phần lõi: không cần mô hình, dữ liệu hay GPU."""
import json

import numpy as np
import pandas as pd
import pytest

from floodlevel import pipeline
from floodlevel.external import final_labels
from floodlevel.metrics import expected_calibration_error, group_bootstrap, summarize
from floodlevel.pipeline import (
    FloodPipeline,
    Vehicle,
    apply_temperature,
    expected_cost_level,
    lower_part_visible,
    nms,
)
from floodlevel.prepare import grouped_split, near_duplicates, parse_name
from floodlevel.video import Track, Tracker, iou


def test_parse_name():
    assert parse_name("car-343-Level0_2") == ("car-343", 0)
    assert parse_name("car2-17-Level4") == ("car2-17", 4)
    with pytest.raises(ValueError):
        parse_name("abc")


def test_reviewed_labels_win_over_drafts():
    df = pd.DataFrame(dict(level=[2, 1, 3, 0], review=["4", None, "skip", "0"]))
    out = final_labels(df)
    assert out.level.tolist() == [4, 1, 0] and out.reviewed.tolist() == [True, False, True]
    assert final_labels(df[["level"]]).level.tolist() == [2, 1, 3, 0]


def test_grouped_split_never_leaks():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 300, 1000)
    df = pd.DataFrame(dict(group=group, level=group % 5))
    df["split"] = grouped_split(df)
    assert (df.groupby("group")["split"].nunique() == 1).all()
    share = df.split.value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.8 and set(share.index) == {"train", "val", "test"}


def test_near_duplicates():
    h = np.zeros((3, 32), np.uint8)
    h[1, 0] = 0b11  # lệch 2 bit
    h[2] = 255
    assert near_duplicates(h, 5) == [(0, 1)]


def test_metrics_count_underestimates():
    m = summarize([0, 2, 4, 3], [0, 1, 2, 4])
    assert m["under_rate"] == 0.5 and m["severe_under_rate"] == 0.25
    assert m["mae"] == 1.0 and m["missed_danger"] == pytest.approx(1 / 3)


def test_calibration_error():
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0
    assert expected_calibration_error([0.9, 0.9], [0, 0]) == pytest.approx(0.9)


def test_bootstrap_contains_estimate():
    y = np.repeat([0, 1], 50)
    p = y.copy()
    p[:10] = 1
    lo, hi = group_bootstrap(y, p, np.arange(100), lambda a, b: (a == b).mean(), n=200)
    assert lo <= 0.9 <= hi


def test_cost_prefers_warning_higher():
    p = np.array([[0.0, 0.55, 0.45, 0.0, 0.0]])
    assert expected_cost_level(p, 1.0)[0] == 1
    assert expected_cost_level(p, 2.0)[0] == 2


def test_temperature_keeps_order_and_sum():
    p = np.array([[0.7, 0.2, 0.05, 0.03, 0.02]])
    q = apply_temperature(p, 2.0)
    assert q.sum() == pytest.approx(1) and q.argmax() == 0 and q.max() < 0.7


def test_nms_drops_overlap():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], float)
    assert nms(boxes, np.array([0.8, 0.9, 0.7]), 0.5) == [1, 2]


def vehicle(level, accepted, kind="ô tô", supported=True):
    n = 3 if kind == "xe máy" else 5
    return Vehicle(kind, [0, 0, 1, 1], 0.9, level, 0.8, [1 / n] * n, supported, True, supported and accepted)


def test_scene_uses_deepest_accepted_vehicle():
    d = FloodPipeline.decide
    assert d([])["status"] == "no_vehicle"
    assert d([vehicle(4, False)])["status"] == "uncertain"
    assert d([vehicle(1, True), vehicle(3, True), vehicle(4, False)])["level"] == 3


def test_scales_are_never_combined():
    d = FloodPipeline.decide
    assert d([vehicle(0, True, "xe máy", supported=False)])["status"] == "unsupported"
    bike = vehicle(2, True, "xe máy")
    assert d([bike])["level"] is None
    assert d([bike])["levels"] == {"xe máy": 2}
    mixed = d([vehicle(1, True), bike, vehicle(0, True, "xe máy"), vehicle(4, False)])
    assert mixed["level"] == 1 and mixed["levels"] == {"ô tô": 1, "xe máy": 2}
    assert d([vehicle(0, True), vehicle(2, False, "xe máy")])["levels"] == {"ô tô": 0}


def test_motorbike_needs_its_own_model_visibility_and_confidence():
    pipe = FloodPipeline.__new__(FloodPipeline)
    pipe.motorbike = None
    pipe.detector = lambda img: [(3, 0.9, [10, 10, 70, 70]), (3, 0.9, [100, 20, 175, 100])]
    img = np.zeros((100, 200, 3), np.uint8)
    unsupported = pipe(img)
    assert unsupported["status"] == "unsupported" and not unsupported["levels"]
    assert all(v["level"] is None and not v["probs"] for v in unsupported["vehicles"])
    pipe.motorbike = object()
    pipe.bike_cfg = {"min_confidence": 0.8}
    probs = iter([[0.1, 0.75, 0.15], [0, 0, 1], [0, 0.8, 0.2], [0, 0, 1]])
    pipe.classify_motorbike = lambda crop: np.array(next(probs))
    assert pipe(img)["status"] == "uncertain"
    result = pipe(img)
    assert result["levels"] == {"xe máy": 1} and result["level"] is None
    assert not result["vehicles"][1]["visible"] and not result["vehicles"][1]["accepted"]


def test_missing_or_wrong_motorbike_weights_leave_car_available(tmp_path, monkeypatch):
    config = {"size": 224, "detector": "detect.onnx", "classifier": "car.onnx"}
    (tmp_path / "deploy.json").write_text(json.dumps(config))
    monkeypatch.setattr(pipeline, "VehicleDetector", lambda path: object())
    monkeypatch.setattr(pipeline, "session", lambda path, **kw: path.name)
    assert FloodPipeline(tmp_path).supported == ["ô tô"]
    config.update(classifier="bike.onnx", sha256="wrong")
    (tmp_path / "motorbike.json").write_text(json.dumps(config))
    assert FloodPipeline(tmp_path).supported == ["ô tô"]
    (tmp_path / "bike.onnx").write_bytes(b"wrong file")
    pipe = FloodPipeline(tmp_path)
    assert pipe.supported == ["ô tô"] and pipe.classifier == "car.onnx" and pipe.motorbike is None


def test_tracker_keeps_identity_and_smooths():
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    t, one_hot = Tracker(), np.eye(5).tolist()
    for k, level in enumerate([1, 1, 3, 1]):  # một khung hình bị đoán nhầm mức 3
        out = t.update([([k * 5, 0, 100 + k * 5, 100], one_hot[level]),
                        ([500, 0, 600, 100], one_hot[4])])
    assert sorted((o.id, o.level) for o in out) == [(1, 1), (2, 4)]
    for _ in range(7):
        t.update([])
    assert t.tracks == []


def test_hidden_lower_part_is_not_trusted():
    # Trường hợp thật: xe buýt ở mép ảnh, bị xe van che gầm, từng bị đoán là mức 4.
    car, van, bus = [60, 260, 470, 450], [690, 220, 940, 455], [780, 137, 930, 226]
    boxes = [car, van, bus]
    assert [lower_part_visible(i, boxes, 960, 850) for i in range(3)] == [True, True, False]
    assert not lower_part_visible(0, [[700, 100, 960, 300]], 960, 850)
    assert not lower_part_visible(0, [[100, 600, 400, 850]], 960, 850)


def test_video_label_says_unknown_when_unsure():
    assert Track(1, [0, 0, 1, 1], [[0.1, 0.9, 0, 0, 0]]).label(0.8) == "#1 muc 1"
    assert Track(2, [0, 0, 1, 1], [[0.5, 0.5, 0, 0, 0]]).label(0.8) == "#2 khong ro"
