"""Test phần xe máy: không cần mạng hay file mô hình."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from floodlevel import collect
from floodlevel.collect import Collector, allowed, parse_page, read_csv, search, split_of
from floodlevel.pipeline import antialias_weights


def page(i, author="An", license_name="CC BY 2.0", **info):
    meta = dict(Artist=dict(value=f'<a href="x">{author}</a>'), LicenseShortName=dict(value=license_name))
    return dict(pageid=i, index=i, imageinfo=[dict(width=1000, height=800, mime="image/jpeg", thumburl=f"img:{i}",
                                                   descriptionurl=f"page:{i}", extmetadata=meta) | info])


def test_only_free_licenses():
    assert all(map(allowed, ["CC BY 2.0", "CC BY-SA 4.0", "CC0", "Public domain", "CC BY-SA 3.0 de"]))
    assert not any(map(allowed, ["CC BY-NC 2.0", "CC BY-ND 4.0", "CC BY-NC-SA 4.0", "GFDL", "Fair use", ""]))


def test_parse_page():
    assert parse_page(page(1))["author"] == "An"
    assert parse_page(page(1, license_name="CC BY-NC 2.0")) is None
    assert parse_page(page(1, width=300)) is None
    assert parse_page(page(1, author="")) is None


def test_small_photos_use_standard_thumbnails():
    raw = "https://upload.wikimedia.org/wikipedia/commons/e/ea/A%27b.jpg?utm_source=x"
    small = "https://thumb.wikimedia.org/wikipedia/commons/thumb/e/ea/A%27b.jpg/{}px-A%27b.jpg"
    assert parse_page(page(1, width=700, thumburl=raw))["url"] == small.format(500)
    assert parse_page(page(1, width=1200, thumburl=raw))["url"] == small.format(960)
    assert parse_page(page(1, width=500, thumburl=raw)) is None
    ready = "https://thumb.wikimedia.org/wikipedia/commons/thumb/9/99/C.jpg/1280px-C.jpg"
    assert parse_page(page(1, width=4000, thumburl=ready + "?utm_source=x"))["url"] == ready


def test_search_follows_pages():
    replies = iter([{"continue": {"gsroffset": 1}, "query": {"pages": [page(1)]}}, {"query": {"pages": [page(2)]}}])
    urls = []

    def fetch(url):
        urls.append(url)
        return json.dumps(next(replies)).encode()

    assert [k for k, _ in search("q", 10, fetch)] == ["1", "2"] and "gsroffset=1" in urls[1]


def test_search_retries_when_api_is_busy(monkeypatch):
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    busy = {"error": {"code": "cirrussearch-too-busy-error"}}
    replies = iter([busy, busy, {"query": {"pages": [page(1)]}}])
    assert [k for k, _ in search("q", 10, lambda url: json.dumps(next(replies)).encode())] == ["1"]
    with pytest.raises(OSError, match="too-busy"):
        list(search("q", 10, lambda url: json.dumps(busy).encode()))


class FakePipe:
    """Mỗi ảnh có một xe máy lớn ở giữa và một xe máy quá nhỏ."""

    def detector(self, img):
        return [(3, 0.9, np.array([200.0, 200, 500, 500])), (3, 0.9, np.array([10.0, 10, 40, 40]))]

    def classify(self, crops):
        return np.tile([0, 0, 0, 1.0, 0], (len(crops), 1))


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(collect.time, "sleep", lambda s: None)
    ext = tmp_path / "external"
    ext.mkdir()
    (ext / "sources.csv").write_text("file,license,author,page\na.jpg,CC BY 2.0,Kiểm Tra,p\n", "utf-8")
    pages = [page(1), page(2), page(3, author="Kiểm Tra"), page(4, author="Bình")]

    def fetch(url):
        if not url.startswith("img:"):
            return json.dumps({"query": {"pages": pages}}).encode()
        seed = {"img:1": 1, "img:2": 1}.get(url, 9)  # ảnh 2 trùng ảnh 1
        img = np.random.default_rng(seed).integers(0, 255, (20, 25, 3), np.uint8)
        return cv2.imencode(".png", cv2.resize(img, (1000, 800), interpolation=cv2.INTER_CUBIC))[1].tobytes()

    return lambda: Collector(FakePipe(), tmp_path / "bike", ext, fetch), tmp_path / "bike"


def test_collect_skips_duplicates_and_test_authors(setup):
    make, out = setup
    assert make().run(100, queries=["q"]) == 2
    rows = read_csv(out / "labels.csv")
    assert [r["file"] for r in rows] == ["commons_1.jpg", "commons_4.jpg"]
    assert rows[0] | {"level": "2", "review": "", "labeler": "model-draft", "x1": "170", "y2": "530"} == rows[0]
    assert [r["author"] for r in read_csv(out / "sources.csv")] == ["An", "Bình"]
    assert make().run(100, queries=["q"]) == 0  # chạy lại không thêm trùng


def test_collect_stops_at_limit(setup):
    make, _ = setup
    assert make().run(1, queries=["q"]) == 1
    assert make().run(100, queries=["q"]) == 1  # làm tiếp phần còn lại


def test_split_is_stable():
    s = pd.Series([split_of(f"tác giả {i}") for i in range(2000)]).value_counts(normalize=True)
    assert abs(s["test"] - 0.25) < 0.04 and abs(s["val"] - 0.15) < 0.04
    assert split_of("An") == split_of("An")


def test_app_preprocessing_matches_training():
    torch = pytest.importorskip("torch")
    from floodlevel.augment import resize

    x = np.random.default_rng(0).random((3, 256, 256), np.float32)
    w = antialias_weights(256, 224)
    np.testing.assert_allclose(w @ x @ w.T, resize(torch.from_numpy(x)[None], 224)[0].numpy(), atol=1e-4)


def test_three_levels_and_warm_start():
    torch = pytest.importorskip("torch")
    from floodlevel.models import FloodNet
    from floodlevel.motorbike import from_car, merge, to_three

    assert to_three([0, 1, 2, 3, 4]).tolist() == [0, 1, 2, 2, 2]
    np.testing.assert_allclose(merge(np.array([[0.1, 0.2, 0.3, 0.3, 0.1]])), [[0.1, 0.2, 0.7]])
    car = FloodNet("convnext_tiny", pretrained=False).eval()
    bike = from_car(car, "convnext_tiny").eval()
    x = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        five, three = car(x)[0], bike(x)[0]
    torch.testing.assert_close(three, torch.stack([five[0], five[1], five[2:].mean()]), atol=1e-4, rtol=1e-4)


def test_reviewed_bikes_only(tmp_path):
    pytest.importorskip("torch")
    from floodlevel.motorbike import load_labels

    (tmp_path / "sources.csv").write_text("file,license,author,page\na.jpg,CC0,An,p\n", "utf-8")
    (tmp_path / "labels.csv").write_text(
        "file,kind,x1,y1,x2,y2,level,labeler,review\n" + "".join(
            f"a.jpg,{k},0,0,9,9,1,x,{r}\n" for k, r in [("xe máy", "4"), ("xe máy", ""), ("xe máy", "skip"),
                                                       ("ô tô", "1"), ("xe máy", "0")]), "utf-8")
    df = load_labels(tmp_path)
    assert df.level.tolist() == [2, 0] and set(df.split) == {split_of("An")}


def test_claude_labels_only_fill_unreviewed(tmp_path):
    pytest.importorskip("torch")
    from floodlevel.motorbike import load_labels

    (tmp_path / "sources.csv").write_text("file,license,author,page\na.jpg,CC0,An,p\n", "utf-8")
    (tmp_path / "labels.csv").write_text(
        "file,kind,x1,y1,x2,y2,level,labeler,review\n" + "".join(
            f"a.jpg,xe máy,{i},0,9,9,2,model-draft,{r}\n" for i, r in enumerate(["1", "", "", "skip", ""])), "utf-8")
    (tmp_path / "claude_labels.csv").write_text(
        "file,x1,y1,x2,y2,label\n" + "".join(
            f"a.jpg,{i},0,9,9,{r}\n" for i, r in enumerate(["0", "0", "skip", "1"])), "utf-8")
    df = load_labels(tmp_path)  # xe cuối không ai gán nhãn: không được lấy nhãn nháp của mô hình
    assert list(zip(df.x1, df.level, df.source, strict=True)) == [(0, 1, "người"), (1, 0, "claude")]
    (tmp_path / "splits.csv").write_text("file,split\na.jpg,val\n", "utf-8")
    assert set(load_labels(tmp_path).split) == {"val"}
    (tmp_path / "splits.csv").write_text("file,split\nb.jpg,val\n", "utf-8")
    with pytest.raises(ValueError, match="a.jpg"):
        load_labels(tmp_path)


def test_gate_needs_every_condition():
    pytest.importorskip("torch")
    from floodlevel.metrics import summarize
    from floodlevel.motorbike import gate, macro_f1

    y = np.repeat([0, 1, 2], 20)
    groups = np.tile(np.arange(10), 6)
    car = np.zeros(60, int)
    noisy = np.random.default_rng(0).integers(0, 3, 60)
    assert macro_f1(y, noisy) == pytest.approx(summarize(y, noisy, classes=3)["macro_f1"])
    good = gate(y, y, car, 0, groups)
    assert good["passed"] and good["lead_over_car_ci90"][0] > 0
    failed = {
        "enough_data": gate(y, y, car, 0, np.where(y == 2, 0, groups)),  # mức 2 chỉ từ một trận ngập
        "recall": gate(y, np.where(y == 1, 2, y), car, 0, groups),
        "beats_car": gate(y, y, y, 0, groups),
        "close_to_val": gate(y, np.where(groups < 4, 0, y), car, 0, groups, val_f1=1.0),
    }
    for name, result in failed.items():
        assert not result["passed"] and not result["checks"][name], name


def test_second_review_replaces_first(tmp_path):
    pytest.importorskip("torch")
    from floodlevel.motorbike import load_labels

    (tmp_path / "sources.csv").write_text("file,license,author,page\na.jpg,CC0,An,p\n", "utf-8")
    (tmp_path / "labels.csv").write_text(
        "file,kind,x1,y1,x2,y2,level,labeler,review\na.jpg,xe máy,0,0,9,9,2,model-draft,\n", "utf-8")
    for name, level in [("claude_labels.csv", 0), ("claude_labels_2.csv", 1)]:
        (tmp_path / name).write_text(f"file,x1,y1,x2,y2,label\na.jpg,0,0,9,9,{level}\n", "utf-8")
    assert load_labels(tmp_path).level.tolist() == [1]


def test_vote_averages_probabilities(monkeypatch):
    pytest.importorskip("torch")
    from floodlevel import motorbike

    monkeypatch.setattr(motorbike, "predict", lambda model, x, size: np.array(model))
    assert motorbike.vote([[[[0.6, 0.4, 0.0]]], [[[0.1, 0.8, 0.1]]]], [None, None]).argmax(1).tolist() == [1]


def test_tune_keeps_events_apart(monkeypatch):
    torch = pytest.importorskip("torch")
    from floodlevel import motorbike

    n = 60
    tr = pd.DataFrame(dict(level=np.tile([0, 1, 2], n // 3), group=[f"trận {i // 6}" for i in range(n)]))
    seen = []

    def fit(x, y, car, backbone, lr, epochs, seed):
        seen.append(set(x.tolist()))
        return lr

    def predict(lr, x, size):  # chỉ một mức học đoán đúng
        trained = seen[-1]
        assert not {i // 6 for i in x.tolist()} & {i // 6 for i in trained}
        return np.eye(3)[x.numpy() % 3 if lr == 1e-4 else np.zeros(len(x), int)]

    monkeypatch.setattr(motorbike, "load_crops", lambda df, folder, top: torch.arange(len(df)))
    monkeypatch.setattr(motorbike, "fit", fit)
    monkeypatch.setattr(motorbike, "predict", predict)
    best, runs = motorbike.tune(tr, None, "x", "cpu")
    assert best["lr"] == 1e-4 and best["cv_macro_f1"] == 1 and len(runs) == len(motorbike.GRID)


@pytest.mark.parametrize("report", [{}, {"val": {"gate": {"passed": False}}},
                                    {"val": {"gate": {"passed": True}}, "test": {}}])
def test_test_split_stays_locked(tmp_path, monkeypatch, report):
    pytest.importorskip("torch")
    from floodlevel import motorbike

    monkeypatch.setattr(motorbike, "REPORT", tmp_path / "r.json")
    monkeypatch.setattr(motorbike, "MODEL", tmp_path / "m.pt")
    monkeypatch.setattr(motorbike, "load_checkpoint", lambda path, dev: (None, {}))
    monkeypatch.setattr(motorbike, "load_labels", lambda folder: pytest.fail("đã đọc nhãn test"))
    (tmp_path / "m.pt").write_bytes(b"")
    (tmp_path / "r.json").write_text(json.dumps(report), "utf-8")
    assert motorbike.main(["--test"]) == 1


def test_wheel_view_keeps_lower_part(tmp_path):
    pytest.importorskip("torch")
    from floodlevel.motorbike import load_crops

    img = np.zeros((100, 60, 3), np.uint8)
    img[45:] = 255  # nửa trên đen, phần bánh xe trắng
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.png"), img)
    df = pd.DataFrame([dict(file="a.png", x1=0, y1=0, x2=60, y2=100)])
    assert load_crops(df, tmp_path, 0.45).min() == 255 and load_crops(df, tmp_path).min() == 0


def test_serving_matches_both_training_views(tmp_path):
    pytest.importorskip("torch")
    from floodlevel.augment import resize
    from floodlevel.motorbike import VIEWS, load_crops
    from floodlevel.pipeline import FloodPipeline

    img = np.random.default_rng(0).integers(0, 256, (139, 172, 3), dtype=np.uint8)
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.png"), img)
    df = pd.DataFrame([dict(file="a.png", x1=3, y1=8, x2=130, y2=121)])

    class CheckInputs:
        def run(self, outputs, inputs):
            for name, top in zip(["image", "wheels"], VIEWS, strict=True):
                expected = resize(load_crops(df, tmp_path, top).float() / 255, 224)
                np.testing.assert_allclose(inputs[name], expected.numpy(), atol=1e-4)
            return [np.array([[0.1, 0.2, 0.7]])]

    pipe = FloodPipeline.__new__(FloodPipeline)
    pipe.shrink = antialias_weights(256, 224)
    pipe.bike_cfg = {"wheel_top": 0.45}
    pipe.motorbike = CheckInputs()
    assert pipe.classify_motorbike(img[8:121, 3:130]).argmax() == 2


def test_export_requires_both_gates_and_the_same_checkpoint(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from floodlevel.download import sha256
    from floodlevel.export_motorbike import check_report

    file = tmp_path / "checkpoint.pt"
    file.write_bytes(b"model")
    ok = {"gate": {"passed": True}}
    report = {"checkpoint_sha256": sha256(file), "val": ok}
    with pytest.raises(ValueError, match="test"):
        check_report(report, file)
    report["test"] = ok
    check_report(report, file)
    file.write_bytes(b"different")
    with pytest.raises(ValueError, match="không khớp"):
        check_report(report, file)
