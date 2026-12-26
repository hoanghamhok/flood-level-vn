"""Gom ảnh xe máy ở đường ngập từ hãng tin Mehr (Iran). Mọi nội dung của Mehr ghi giấy phép CC BY 4.0.

python -m floodlevel.mehr 1398-01 1399-09    các tháng theo lịch Iran

Đọc sơ đồ trang theo ngày, chỉ mở bộ ảnh có tiêu đề về ngập lụt, dò xe máy trên ảnh nhỏ rồi mới tải ảnh lớn.
robots.txt của Mehr cho phép, trừ /search. Mỗi lượt gọi cách nhau vài giây.
"""
import argparse
import gzip
import http.client
import json
import re
import sys
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

from .collect import MOTORBIKE, OUT, Collector
from .commons import FIELDS, SCAN_SCORE
from .openverse import Client, Stop
from .paths import MODELS
from .pipeline import FloodPipeline

SITE = "https://www.mehrnews.com"
LICENSE = "licensed under a Creative Commons Attribution 4.0 International License"
AUTHOR = "Mehr News Agency"
WATER = re.compile(r"\b(سیل|سیلاب\w*|سیلزد\w*|آبگرفت\w*|آب گرفت\w*)\b")
# Ảnh ngoài Iran thường do hãng khác chụp, giấy phép của Mehr chưa chắc áp dụng.
ABROAD = re.compile(r"\b(" + "|".join((
    "غزه فلسطین فلوریدا آمریکا پاکستان افغانستان هند چین ژاپن اندونزی مالزی تایلند ویتنام فیلیپین بنگلادش "
    "نپال سریلانکا ترکیه عراق سوریه لبنان یمن عربستان امارات عمان کویت قطر ایتالیا فرانسه آلمان اسپانیا "
    "انگلیس بریتانیا استرالیا برزیل مکزیک کلمبیا کنیا سودان سومالی موزامبیک نیجریه لیبی یونان روسیه جهان "
    "کشورهای ونیز تگزاس کالیفرنیا جاکارتا بغداد استانبول دبی اروپا آفریقا آسیا کوبا هاوانا"
).split()) + r")\b")
CROWD = re.compile(r"تشییع|راهپیمایی|سیل (خروشان|جمعیت|مردم|عاشقان|عزاداران)")  # "biển người", không phải lũ
# Ảnh cứu trợ, thị sát, thiệt hại chụp sau khi nước rút: xem 300 ảnh chỉ thấy xe trên đất khô.
AFTER = re.compile(r"امداد|بازدید|خسار|پس از|کمک|اسامی|مدارس|بازسازی|جلسه|نشست|لایروبی|ساخت|مانور|اسکان|اردوگاه")
PAUSE = 4


def title_of(url: str) -> str:
    """Tiêu đề bộ ảnh nằm ở cuối địa chỉ, các từ nối bằng dấu gạch."""
    text = urllib.parse.unquote(url).rsplit("/", 1)[-1]
    return " ".join(re.sub(r"[-\u200c]", " ", text).replace("ي", "ی").replace("ك", "ک").split())


def wanted(title: str) -> bool:
    return bool(WATER.search(title)) and not any(p.search(title) for p in (ABROAD, CROWD, AFTER))


def galleries(sitemap: str) -> list[str]:
    """Bộ ảnh có tiêu đề về ngập lụt trong sơ đồ trang của một ngày."""
    urls = re.findall(r"<loc>([^<]*/photo/\d+/[^<]*)</loc>", sitemap)
    return [u for u in dict.fromkeys(urls) if wanted(title_of(u))]


def photos(page: str) -> list[str]:
    """Địa chỉ ảnh lớn của một bộ ảnh; trang không ghi giấy phép mở thì bỏ cả bộ."""
    if LICENSE not in page:
        return []
    return list(dict.fromkeys(re.findall(r'"(https://media\.mehrnews\.com/d/[\d/]+/4/\d+\.jpg)(?:\?ts=\d+)?"', page)))


class Resumed:
    """Máy chủ ảnh hay đóng kết nối giữa file lớn; xin tiếp phần còn lại bằng Range."""

    def __init__(self, request, timeout, sleep=time.sleep):
        self.request, self.timeout, self.sleep, self.got, self.resumes = request, timeout, sleep, 0, 0
        self.body = urllib.request.urlopen(request, timeout=timeout)
        self.headers = self.body.headers
        size = self.headers.get("Content-Length") or ""
        self.size = int(size) if size.isdigit() and self.headers.get("Accept-Ranges") == "bytes" else 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.body.close()

    def read(self, n: int) -> bytes:
        while True:
            try:
                data = self.body.read(n)
            except (OSError, http.client.HTTPException):
                if self.got >= self.size:
                    raise
                data = b""
            self.got += len(data)
            if data or self.got >= self.size or self.resumes >= 10:
                return data
            self.resumes += 1
            self.body.close()
            self.sleep(1)
            self.request.add_header("Range", f"bytes={self.got}-")
            self.body = urllib.request.urlopen(self.request, timeout=self.timeout)
            if self.body.status != 206:
                raise OSError("máy chủ không cho tải tiếp")


def compressed(request, timeout):
    """Xin bản nén: sơ đồ trang nhỏ đi khoảng năm lần, đỡ bị ngắt giữa chừng."""
    request.add_header("Accept-Encoding", "gzip")
    return Resumed(request, timeout)


class MehrCollector(Collector):
    def __init__(self, pipe, client: Client, out=OUT, **kw):
        super().__init__(pipe, out, fetch=client.get, pause=PAUSE, **kw)
        self.client = client

    def load(self, url: str) -> bytes:
        for _ in range(3):  # máy chủ hay ngắt giữa chừng
            self.client.sleep(self.pause)
            try:
                data = self.fetch(urllib.parse.quote(urllib.parse.unquote(url), safe=":/"))
                return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
            except http.client.HTTPException as e:
                error = e
        raise OSError(f"tải dở nhiều lần: {error!r}")

    def note(self, table: str, fields: list[str], row: dict) -> None:
        if table == "sources.csv":
            super().note("commons.csv", FIELDS, row)
        super().note(table, fields, row)

    def has_bike(self, data: bytes) -> bool:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return img is not None and any(c == MOTORBIKE and s >= SCAN_SCORE for c, s, _ in self.pipe.detector(img))

    def gallery(self, url: str) -> tuple[int, int]:
        page = self.load(url).decode("utf-8", "replace")
        day = re.search(r'"datePublished":"(\d{4}-\d\d-\d\d)', page)
        seen = got = 0
        for large in photos(page):
            seen += 1
            try:
                if not self.has_bike(self.load(large.replace("/4/", "/3/"))):
                    continue
                data = self.load(large)
            except OSError as e:
                print(f"  bỏ qua {large}: {e}", flush=True)
                continue
            number = re.search(r"(\d+)\.jpg$", large)[1]
            got += self.keep(dict(file=f"mehr_{number}.jpg", url=large, license="CC BY 4.0", author=AUTHOR, page=url,
                                  license_url="https://creativecommons.org/licenses/by/4.0", title=title_of(url),
                                  tags="Iran", date=day[1] if day else ""), data)
        return seen, got

    def month(self, year: int, month: int) -> int:
        total = failures = 0
        for day in range(1, 32):
            key = f"mehr-{year}-{month:02d}-{day:02d}"
            if key in self.seen:
                continue
            try:
                found = galleries(self.load(f"{SITE}/sitemap/{year}/{month:02d}/{day:02d}/sitemap.xml").decode("utf-8"))
                failures = 0
            except OSError as e:
                if getattr(e, "code", None) != 404:  # 404: tháng không có ngày này
                    print(f"  chưa đọc được {key}, lần chạy sau thử lại: {e}", flush=True)
                    failures += 1
                    if failures >= 5:
                        raise Stop("Lỗi mạng năm lần liền") from e
                    continue
                found = []
            for url in found:
                name = "mehr-" + re.search(r"/photo/(\d+)/", url)[1]
                if name in self.seen:
                    continue
                try:
                    seen, got = self.gallery(url)
                except (OSError, ValueError) as e:
                    print(f"  bỏ qua {url}: {e}", flush=True)
                    continue
                self.mark(name)
                total += got
                print(f"{year}-{month:02d}-{day:02d}: xem {seen}, thêm {got} (đã tải "
                      f"{self.client.state['bytes'] / 1e6:.0f} MB) {title_of(url)}", flush=True)
            self.mark(key)
        return total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("months", nargs="+", help="tháng theo lịch Iran, ví dụ 1398-01")
    p.add_argument("--max-mb", type=float, default=100, help="trần dung lượng của đợt, không vượt được 100")
    p.add_argument("--round", default="1", help="tên đợt; mỗi đợt có trần dung lượng riêng")
    a = p.parse_args()
    client = Client(OUT / "mehr" / f"state-{a.round}.json", int(a.max_mb * 1e6), opener=compressed)
    c = MehrCollector(FloodPipeline(MODELS), client)
    try:
        for m in a.months:
            print(f"Tháng {m}: thêm {c.month(*map(int, m.split('-')))} xe", flush=True)
    except (Stop, OSError) as e:
        print(f"Dừng: {e}. Chạy lại lệnh này để làm tiếp.")
    print(json.dumps(client.state))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
