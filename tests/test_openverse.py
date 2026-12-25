"""Test phần gom ảnh Openverse bằng dữ liệu giả: không gọi mạng, không cần file mô hình."""
import io
import json
import urllib.error

import cv2
import numpy as np
import pytest
from PIL import Image

from floodlevel.collect import AGENT, append_csv, read_csv
from floodlevel.events import DROP, assign
from floodlevel.openverse import CAP, Client, OpenverseCollector, Stop, parse


def photo(i, creator="An", **extra):
    return dict(id=f"uuid-{i}", title="Flooded street", creator=creator, creator_url="https://www.flickr.com/photos/a",
                foreign_landing_url=f"https://www.flickr.com/photos/a@N01/{i}", license="by-sa", license_version="2.0",
                url=f"https://live.staticflickr.com/1/{i}_x_b.jpg",
                license_url="https://creativecommons.org/licenses/by-sa/2.0/",
                tags=[dict(name="pattaya", accuracy=None), dict(name="flood", accuracy=0.9)]) | extra


def picture(seed, when=None):
    small = np.random.default_rng(seed).integers(0, 255, (20, 25, 3), np.uint8)
    out, exif = io.BytesIO(), Image.Exif()
    if when:
        exif.get_ifd(0x8769)[0x9003] = when
    big = cv2.resize(small, (1000, 800), interpolation=cv2.INTER_CUBIC)
    Image.fromarray(big).save(out, "JPEG", quality=90, exif=exif)
    return out.getvalue()


class Web:
    """Mạng giả: url -> bytes, hoặc lỗi để ném ra. Ghi lại mọi yêu cầu."""

    def __init__(self, photos=(), pictures=None):
        self.pages, self.pictures, self.calls, self.agents = [list(photos)], pictures or {}, [], set()
        self.fail, self.now, self.slept, self.lengths = [], 1000.0, [], True

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def open(self, request, timeout):
        url = request.full_url
        self.calls.append(url)
        self.agents.add(request.get_header("User-agent"))
        if self.fail and (e := self.fail.pop(0)):
            raise e
        if "api.openverse.org" in url:
            n = int(url.rsplit("page=", 1)[1])
            data = json.dumps(dict(results=self.pages[n - 1], page_count=len(self.pages))).encode()
        else:
            data = self.pictures[url.split("/")[-1].split("_")[0]]
        r = io.BytesIO(data)
        r.headers = {"Content-Length": str(len(data))} if self.lengths else {}
        return r

    @property
    def images(self):
        return [u.split("/")[-1].split("_")[0] for u in self.calls if "staticflickr" in u]


def error(code, headers=None, body=b""):
    return urllib.error.HTTPError("u", code, "x", headers or {}, io.BytesIO(body))


class FakePipe:
    def detector(self, img):
        return [(3, 0.9, np.array([200.0, 200, 500, 500]))]

    def classify(self, crops):
        return np.tile([1.0, 0, 0, 0, 0], (len(crops), 1))


@pytest.fixture
def make(tmp_path):
    ext = tmp_path / "external"
    (ext / "images").mkdir(parents=True)
    (ext / "images" / "a.jpg").write_bytes(picture(99))
    (ext / "sources.csv").write_text(
        "file,license,author,page\na.jpg,CC BY 2.0,Bem photography:,"
        "https://commons.wikimedia.org/wiki/File:Street_flood_in_Saigon_(10721187326).jpg\n", "utf-8")
    out = tmp_path / "bike"

    def build(web, cap=CAP):
        client = Client(out / "openverse" / "state.json", cap, web.open, lambda: web.now, web.sleep)
        return OpenverseCollector(FakePipe(), client, out, ext)

    build.out = out
    return build


def test_only_clear_open_licenses():
    assert parse(photo(1))["license"] == "CC BY-SA 2.0"
    zero = dict(license="cc0", license_version="1.0", license_url="https://creativecommons.org/publicdomain/zero/1.0/")
    assert parse(photo(1, **zero))["license"] == "CC0"
    bad = [dict(license="by-nc", license_url="https://creativecommons.org/licenses/by-nc/2.0/"), dict(license=None),
           dict(license_url=None), dict(license="by"), dict(license_version=""), dict(creator=None),
           dict(foreign_landing_url=""), dict(url="https://example.com/a.jpg")]
    assert not any(parse(photo(1, **b)) for b in bad)


def test_saves_credit_and_date(make):
    web = Web([photo(1), photo(2, "Bình")], {"1": picture(1, "2024:10:16 08:30:00"), "2": picture(2)})
    assert make(web).run(["q"]) == 2
    a, b = read_csv(make.out / "openverse.csv")
    assert (a["file"], a["license"], a["author"], a["page"], a["date"]) == (
        "flickr_1.jpg", "CC BY-SA 2.0", "An", "https://www.flickr.com/photos/a@N01/1", "2024-10-16T08:30:00")
    assert a["image_url"].startswith("https://live.staticflickr.com/") and a["license_url"].endswith("/by-sa/2.0/")
    assert a["tags"] == "pattaya"  # tag máy đoán bị loại
    assert b["date"] == ""  # không có thì để trống, không đoán
    assert [r["file"] for r in read_csv(make.out / "sources.csv")] == ["flickr_1.jpg", "flickr_2.jpg"]
    assert {r["review"] for r in read_csv(make.out / "labels.csv")} == {""}
    assert web.agents == {AGENT} and "@" not in AGENT and "hoang" not in AGENT


def test_skips_photos_already_held(make):
    append = [dict(file="commons_5.jpg", license="CC BY 2.0", author="X", page="File:Bike_(123456789).jpg")]
    make.out.mkdir()
    append_csv(make.out / "sources.csv", ["file", "license", "author", "page"], append)
    web = Web([photo(10721187326), photo(2, "Bem Photography"), photo(123456789), photo(4), photo(5), photo(6, "Bình")],
              {"4": picture(99), "5": picture(5), "6": picture(5)})  # 4 trùng data/external, 6 trùng 5
    assert make(web).run(["q"]) == 1
    assert web.images == ["4", "5", "6"]  # ba ảnh đầu bị loại trước khi tải
    assert [r["file"] for r in read_csv(make.out / "labels.csv")] == ["flickr_5.jpg"]


def test_long_block_stops_and_is_remembered(make, capsys):
    web = Web([photo(1)], {"1": picture(1)})
    web.fail = [error(429, body=b'{"detail": "Request was throttled. Expected available in 86358 seconds."}')]
    assert make(web).run(["q", "r"]) == 0
    assert len(web.calls) == 1 and "Hết lượt" in capsys.readouterr().out
    web.now += 86000
    assert make(web).run(["q"]) == 0 and len(web.calls) == 1  # chưa tới giờ: không gửi yêu cầu nào
    web.now += 400
    assert make(web).run(["q"]) == 1


def test_unknown_block_waits_a_day_and_short_block_waits(make):
    web = Web([photo(1)], {"1": picture(1)})
    web.fail = [error(429, {"Retry-After": "7"})]
    assert make(web).run(["q"]) == 1 and web.slept[0] == 8
    web.fail = [error(429)]
    client = make(web).client
    with pytest.raises(Stop):
        client.get("https://api.openverse.org/v1/images/?page=1")
    assert client.state["not_before"] >= web.now + 86400


def test_refusal_stops_everything(make):
    web = Web([photo(1)])
    web.fail = [error(403)]
    assert make(web).run(["q", "r", "s"]) == 0 and len(web.calls) == 1


@pytest.mark.parametrize("lengths", [True, False])
def test_cap_is_hard_and_counts_all_runs(make, lengths):
    photos = {str(i): picture(i) for i in range(1, 6)}
    web = Web([photo(i, f"người {i}") for i in range(1, 6)], photos)
    web.lengths = lengths
    cap = int(2.5 * len(photos["1"]))
    first = make(web, cap).run(["q"])
    state = json.loads((make.out / "openverse" / "state.json").read_text())
    assert 1 <= first <= 2 and state["bytes"] <= cap
    assert make(web, cap).run(["q"]) == 0
    assert json.loads((make.out / "openverse" / "state.json").read_text())["bytes"] <= cap
    assert Client(make.out / "x.json", 10 * CAP).cap == CAP  # tham số không nâng được trần


def test_resumes_after_interruption(make, monkeypatch):
    web = Web([photo(1), photo(2, "Bình")], {"1": picture(1), "2": picture(2)})
    collector = make(web)

    def crash(crops):
        raise KeyboardInterrupt

    collector.pipe.classify = crash  # ngắt sau khi đã ghi ảnh, trước khi ghi nhãn
    with pytest.raises(KeyboardInterrupt):
        collector.run(["q"])
    assert (make.out / "images" / "flickr_1.jpg").exists() and not read_csv(make.out / "labels.csv")
    web.calls.clear()
    assert make(web).run(["q"]) == 2
    assert web.images == ["1", "2"] and len(web.calls) == 2  # trang tìm kiếm lấy từ bản đã lưu
    for table in ("sources.csv", "openverse.csv", "labels.csv", "splits.csv"):
        assert [r["file"] for r in read_csv(make.out / table)] == ["flickr_1.jpg", "flickr_2.jpg"]
    web.calls.clear()
    assert make(web).run(["q"]) == 0 and web.calls == []


def test_removed_photo_is_not_retried(make):
    web = Web([photo(1), photo(2)], {"2": picture(2)})
    web.fail = [None, error(404)]
    assert make(web).run(["q"]) == 1
    web.calls.clear()
    assert make(web).run(["q"]) == 0 and web.calls == []


def row(name, author, title="", split=None, date=""):
    known = {"split": split} if split else {}
    return dict(file=name, author=author, page="", title=title, tags="", date=date) | known


def splits(new, fixed=(), external=()):
    return [r["split"] for r in assign(new, list(fixed), list(external))]


def test_one_flood_stays_in_one_split():
    new = [row(f"{i}", f"người {i}", t) for i, t in enumerate(
        ["Flooded Pattaya", "pattaya street", "Pattaya 2024"])] + [row("9", "người 0")]
    assert len(set(splits(new))) == 1
    out = assign([row("a", "A", "Jakarta 2013"), row("b", "B", "Jakarta 2020")], [], [])
    assert out[0]["group"] != out[1]["group"]  # khác năm rõ ràng
    near = [row("a", "A", "Jakarta", date="2013-01-17"), row("b", "B", "Jakarta", date="2013-01-20")]
    far = [near[0], row("b", "B", "Jakarta", date="2013-11-20")]
    assert len({r["group"] for r in assign(near, [], [])}) == 1 and len({r["group"] for r in assign(far, [], [])}) == 2


def test_new_photos_follow_fixed_splits_and_external():
    hanoi = dict(file="h.jpg", author="Ngocnb", page="https://commons.wikimedia.org/wiki/File:Hanoi_Floods_2008a.JPG")
    assert splits([row("a", "A", "Pigs in flood Old Quarter, Hà Nội")], external=[hanoi]) == ["test"]
    fixed = [row("x", "RG72", "Quảng Ngãi 2013", "val"), row("y", "B", "Jakarta 2002", "train"),
             row("z", "McKay Savage from London, UK", "", "val")]
    new = [row("a", "A", "quangngai flood"), row("b", "McKay Savage"), row("c", "A2", "Jakarta and Quang Ngai")]
    assert splits(new, fixed) == ["val", "val", DROP]
