"""Test phần rà Wikimedia bằng dữ liệu giả."""
import json

from floodlevel.collect import read_csv
from floodlevel.commons import CommonsCollector
from floodlevel.events import assign
from floodlevel.openverse import CAP, Client
from tests.test_openverse import FakePipe, Web, picture, row


def page(i, author, **meta):
    values = dict(Artist=author, LicenseShortName="CC BY 2.0", DateTimeOriginal="2020-10-01 08:00:00",
                  ImageDescription="<p>Street</p>", Categories="Floods in Indonesia") | meta
    return dict(pageid=i, index=i, imageinfo=[dict(
        width=4000, height=3000, mime="image/jpeg", descriptionurl=f"page:{i}",
        thumburl=f"https://thumb.wikimedia.org/x/{i}.jpg/1280px-{i}.jpg",
        extmetadata={k: dict(value=v) for k, v in values.items()})])


class Commons(Web):
    def open(self, request, timeout):
        url = request.full_url
        if "api.php" not in url:
            self.pictures[url.split("/")[-1]] = self.pictures[int(url.split("-")[-1][:-4])]
        else:
            self.pictures["api.php?action=query&format=json&formatversion=2&generator=search&gsrnamespace=6&gsrsearch="
                          ] = b""
            self.pictures[url.split("/")[-1].split("_")[0]] = json.dumps({"query": {"pages": self.pages[0]}}).encode()
        return super().open(request, timeout)


def test_scans_small_photo_before_downloading_large_one(tmp_path):
    (tmp_path / "ext").mkdir()
    web = Commons([page(1, "An"), page(2, "Bình"), page(3, "Judgefloro")], {i: picture(i) for i in (1, 2, 3)})
    pipe = FakePipe()
    found = pipe.detector
    pipe.detector = lambda img: [] if len(web.calls) == 4 else found(img)  # ảnh 2 không có xe
    client = Client(tmp_path / "state.json", CAP, web.open, lambda: web.now, web.sleep)
    assert CommonsCollector(pipe, client, tmp_path / "bike", tmp_path / "ext").run(["Floods in X"]) == 1
    assert [u.split("/")[-1] for u in web.calls[1:]] == ["330px-1.jpg", "1280px-1.jpg", "330px-2.jpg"]
    kept = read_csv(tmp_path / "bike" / "commons.csv")
    assert [(r["file"], r["date"], r["title"]) for r in kept] == [("commons_1.jpg", "2020-10-01", "Street")]
    assert [r["file"] for r in read_csv(tmp_path / "bike" / "splits.csv")] == ["commons_1.jpg"]


def test_same_country_and_days_is_one_flood():
    a, b, c = (row(str(i), f"người {i}", f"làng {i}", date=d) | {"tags": "Floods in Indonesia"}
               for i, d in enumerate(["2025-12-01", "2025-12-09", "2024-12-01"]))
    groups = [r["group"] for r in assign([a, b, c], [], [])]
    assert groups[0] == groups[1] != groups[2]
