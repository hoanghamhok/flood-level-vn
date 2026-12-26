"""Test gom ảnh từ Mehr: không cần mạng hay file mô hình."""
import gzip
import http.client
import urllib.error
import urllib.parse

import cv2
import numpy as np
import pytest

from floodlevel import mehr
from floodlevel.collect import read_csv

FLOOD = "https://www.mehrnews.com/photo/11/" + urllib.parse.quote("آبگرفتگی-معابر-اهواز")
OTHER = "https://www.mehrnews.com/photo/12/" + urllib.parse.quote("وسیله-نقلیه")
ABROAD = "https://www.mehrnews.com/photo/13/" + urllib.parse.quote("سیل-در-غزه")
DAY = "".join(f"<url><loc>{u}</loc></url>" for u in (FLOOD, OTHER, ABROAD))
PAGE = ('"datePublished":"2020-11-30T08:00:00Z" All Content by Mehr News Agency is ' + mehr.LICENSE +
        ' <a href="https://media.mehrnews.com/d/2020/11/30/4/7.jpg"><img src="https://media.mehrnews.com/d/2020/11/30/3/7.jpg">')


def test_only_flood_galleries_with_open_license():
    assert mehr.galleries(DAY) == [FLOOD]  # "وسیله" chứa chữ "سیل" nhưng không phải lũ
    assert mehr.photos(PAGE) == ["https://media.mehrnews.com/d/2020/11/30/4/7.jpg"]
    assert mehr.photos(PAGE.replace('7.jpg"', '7.jpg?ts=148"')) == mehr.photos(PAGE)  # một số năm có thêm đuôi này
    assert mehr.photos(PAGE.replace("Attribution 4.0", "Attribution-NonCommercial 4.0")) == []
    assert mehr.wanted("سیل در سیستان") and not mehr.wanted("سیل خروشان مردم تهران")


class Pipe:
    def detector(self, img):
        return [(3, 0.9, np.array([200.0, 200, 500, 500]))]

    def classify(self, crops):
        return np.tile([1.0, 0, 0, 0, 0], (len(crops), 1))


class Web:
    def __init__(self):
        self.calls, self.broken, self.state = [], [http.client.IncompleteRead(b"")], dict(bytes=0)
        _, png = cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (800, 1000, 3), np.uint8))
        self.image = png.tobytes()

    def sleep(self, seconds):
        assert seconds >= 2

    def get(self, url):
        self.calls.append(url)
        if "sitemap" in url:
            if url.endswith("/01/31/sitemap.xml"):
                raise urllib.error.HTTPError(url, 404, "", {}, None)
            return gzip.compress((DAY if "/01/01/" in url else "").encode())
        if "/photo/" in url:
            return PAGE.encode()
        if self.broken:
            raise self.broken.pop()
        return self.image


def test_month_keeps_source_and_resumes(tmp_path):
    pytest.importorskip("cv2")
    (tmp_path / "external").mkdir()
    web = Web()
    make = lambda: mehr.MehrCollector(Pipe(), web, tmp_path / "bike", external=tmp_path / "external")  # noqa: E731
    assert make().month(1399, 1) == 1
    row = read_csv(tmp_path / "bike" / "commons.csv")[0]
    assert row["file"] == "mehr_7.jpg" and row["license"] == "CC BY 4.0" and row["date"] == "2020-11-30"
    assert row["author"] == mehr.AUTHOR and row["tags"] == "Iran" and row["page"] == FLOOD
    before = len(web.calls)
    assert make().month(1399, 1) == 0 and len(web.calls) == before  # chạy lại không tải gì thêm


def test_agency_photos_are_grouped_by_date():
    from floodlevel.events import assign

    rows = [dict(file=f, author=mehr.AUTHOR, title="x", tags="Iran", date=d)
            for f, d in [("a", "2019-03-25"), ("b", "2019-04-02"), ("c", "2020-11-30")]]
    a, b, c = (r["group"] for r in assign(rows, [], []))
    assert a == b != c


def test_cut_download_resumes_where_it_stopped(monkeypatch):
    whole, asked = bytes(range(256)) * 10, []

    class Body:
        status, headers = 206, {"Content-Length": str(len(whole)), "Accept-Ranges": "bytes"}

        def __init__(self, start):
            self.left = whole[start:start + 1000]  # mỗi kết nối chỉ gửi được 1000 byte

        def read(self, n):
            out, self.left = self.left[:n], self.left[n:]
            return out

        def close(self):
            pass

    def urlopen(request, timeout):
        asked.append(request.get_header("Range"))
        return Body(int(asked[-1][6:-1]) if asked[-1] else 0)

    monkeypatch.setattr(mehr.urllib.request, "urlopen", urlopen)
    r = mehr.Resumed(mehr.urllib.request.Request("https://x/y.jpg"), 5, sleep=lambda s: None)
    assert b"".join(iter(lambda: r.read(300), b"")) == whole
    assert asked == [None, "bytes=1000-", "bytes=2000-"]
