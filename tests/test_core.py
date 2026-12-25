"""Test phần lõi: không cần mô hình, dữ liệu hay GPU."""
import numpy as np
import pandas as pd
import pytest

from floodlevel.external import final_labels
from floodlevel.metrics import expected_calibration_error, group_bootstrap, summarize
from floodlevel.pipeline import (
    SUPPORTED,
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


def vehicle(level, accepted, kind="ô tô"):
    supported = kind in SUPPORTED
    return Vehicle(kind, [0, 0, 1, 1], 0.9, level, 0.8, [0.2] * 5, supported, True, supported and accepted)


def test_scene_uses_deepest_accepted_vehicle():
    d = FloodPipeline.decide
    assert d([])["status"] == "no_vehicle"
    assert d([vehicle(4, False)])["status"] == "uncertain"
    assert d([vehicle(1, True), vehicle(3, True), vehicle(4, False)])["level"] == 3


def test_motorbike_never_decides():
    d = FloodPipeline.decide
    assert d([vehicle(0, True, "xe máy")])["status"] == "unsupported"
    assert d([vehicle(2, True), vehicle(4, True, "xe máy")])["level"] == 2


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
