"""Gom ảnh xe máy ngập từ Flickr qua Openverse, chỉ lấy ảnh có giấy phép mở.

python -m floodlevel.openverse    gom tới khi hết từ khóa, hết lượt hoặc đủ trần dung lượng

Openverse giới hạn số lượt gọi khi không có tài khoản. Bị báo hết lượt thì chương trình ghi lại giờ được gọi tiếp rồi
dừng; chạy lại trước giờ đó thì không gửi yêu cầu nào. Trần dung lượng tính cộng dồn qua mọi lần chạy.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from .collect import AGENT, MAX_WAIT, OUT, Collector, allowed, append_csv, read_csv
from .events import DROP, assign, person
from .external import EXT
from .paths import MODELS
from .pipeline import FloodPipeline

API = "https://api.openverse.org/v1/images/"
CAP = 100_000_000  # byte, gồm cả trang tìm kiếm lẫn ảnh
PAGE_SIZE = 20
DEFAULT_BLOCK = 24 * 3600
FIELDS = ["file", "license", "license_url", "author", "author_url", "page", "title", "tags", "date", "image_url",
          "openverse_id", "retrieved"]
QUERIES = [
    "flood motorcycle", "flood motorbike", "flooded street motorbike", "flood scooter street",
    "waterlogging motorcycle", "flood Saigon motorbike", "pattaya flooded street", "flood Hanoi", "flood Saigon",
    "flooded scooter", "flood Vietnam street", "flood Jakarta", "flood Bangkok", "flood Manila street", "banjir",
]


class Stop(Exception):
    """Phải dừng cả đợt gom, không phải bỏ qua một ảnh."""


class Client:
    """Tải có trần dung lượng cứng và nhớ giờ được gọi lại, kể cả khi chương trình bị ngắt."""

    def __init__(self, state_file: Path, cap: int = CAP, opener=urllib.request.urlopen, clock=time.time,
                 sleep=time.sleep):
        self.file, self.opener, self.clock, self.sleep = state_file, opener, clock, sleep
        self.cap = min(cap, CAP)
        self.state = dict(bytes=0, not_before=0)
        if state_file.exists():
            self.state |= json.loads(state_file.read_text("utf-8"))

    def save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        part = self.file.with_suffix(".tmp")
        part.write_text(json.dumps(self.state), "utf-8")
        part.replace(self.file)

    def ready(self) -> None:
        wait = self.state["not_before"] - self.clock()
        if wait > 0:
            at = datetime.fromtimestamp(self.state["not_before"]).strftime("%H:%M %d/%m/%Y")
            raise Stop(f"Hết lượt, chỉ được gọi lại sau {at}")
        if self.state["bytes"] >= self.cap:
            raise Stop(f"Đã đủ trần {self.cap / 1e6:.0f} MB")

    def limited(self, e: urllib.error.HTTPError) -> None:
        """Chờ nếu ngắn; nếu dài thì ghi giờ được gọi lại rồi dừng."""
        after = (e.headers.get("Retry-After") if e.headers else None) or ""
        body = e.read(2000).decode("utf-8", "replace") if e.fp else ""
        told = re.search(r"(\d+) seconds?", body)
        wait = int(after) if after.isdigit() else int(told[1]) if told else DEFAULT_BLOCK
        self.state["not_before"] = self.clock() + wait + 1
        self.save()
        if wait > MAX_WAIT:
            self.ready()
        self.sleep(wait + 1)

    def get(self, url: str, tries: int = 4) -> bytes:
        for attempt in range(tries):
            if attempt == 0 or self.state["bytes"] >= self.cap:
                self.ready()
            try:
                request = urllib.request.Request(url, headers={"User-Agent": AGENT})
                with self.opener(request, timeout=30) as r:
                    return self.read(r)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    self.limited(e)
                elif e.code in (401, 403):
                    raise Stop(f"Máy chủ từ chối ({e.code}) {url.split('?')[0]}") from e
                elif e.code < 500 or attempt == tries - 1:
                    raise
                else:
                    self.sleep(5 * (attempt + 1))
            except OSError:
                if attempt == tries - 1:
                    raise
                self.sleep(5 * (attempt + 1))
        raise Stop("Vẫn bị báo hết lượt sau nhiều lần chờ")

    def read(self, r) -> bytes:
        left = self.cap - self.state["bytes"]
        size = r.headers.get("Content-Length") or ""
        if size.isdigit() and int(size) > left:
            raise Stop(f"File tiếp theo sẽ vượt trần {self.cap / 1e6:.0f} MB")
        parts, got = [], 0
        try:
            while got < left and (chunk := r.read(min(65536, left - got))):
                parts.append(chunk)
                got += len(chunk)
        finally:  # tải dở cũng tính vào trần
            self.state["bytes"] += got
            self.save()
        if got >= left and not (size.isdigit() and int(size) == got):
            raise Stop(f"Đã chạm trần {self.cap / 1e6:.0f} MB")
        if size.isdigit() and got < int(size):
            raise OSError("tải thiếu dữ liệu")
        return b"".join(parts)


def license_name(r: dict) -> str | None:
    """Tên giấy phép; None nếu không phải giấy phép mở hoặc thông tin không khớp nhau."""
    code, version = str(r.get("license") or "").lower(), str(r.get("license_version") or "")
    path = {"by": "licenses/by", "by-sa": "licenses/by-sa", "cc0": "publicdomain/zero",
            "pdm": "publicdomain/mark"}.get(code)
    if path is None or not re.match(rf"https?://creativecommons\.org/{path}/\d", str(r.get("license_url") or "")):
        return None
    name = {"cc0": "CC0", "pdm": "Public domain"}.get(code, f"CC {code.upper()} {version}")
    return name if allowed(name) else None


def parse(r: dict) -> dict | None:
    """Thông tin một ảnh Flickr; None nếu giấy phép không rõ, thiếu tác giả hoặc link gốc."""
    name = license_name(r)
    page, url = str(r.get("foreign_landing_url") or ""), str(r.get("url") or "")
    photo = re.match(r"https://www\.flickr\.com/photos/[^/]+/(\d+)/?$", page)
    if not name or not r.get("creator") or not photo:
        return None
    if not re.match(r"https://(live|farm\d+)\.staticflickr\.com/", url):
        return None
    # Tag có accuracy là do máy đoán ("flood" ở ảnh đồi núi), không dùng làm thông tin.
    tags = [t["name"] for t in r.get("tags") or [] if t.get("accuracy") is None]
    return dict(id=photo[1], file=f"flickr_{photo[1]}.jpg", url=url, image_url=url, page=page, license=name,
                license_url=r["license_url"], author=" ".join(r["creator"].split()),
                author_url=r.get("creator_url") or "", title=" ".join((r.get("title") or "").split()),
                tags=";".join(tags), openverse_id=r.get("id") or "")


def taken(data: bytes) -> str:
    """Ngày chụp ghi trong file ảnh; rỗng nếu không có. Openverse không cho biết ngày chụp, và không được đoán."""
    try:
        text = str(Image.open(io.BytesIO(data)).getexif().get_ifd(0x8769).get(0x9003) or "")
        return datetime.strptime(text[:19], "%Y:%m:%d %H:%M:%S").isoformat()
    except (OSError, ValueError, SyntaxError):
        return ""


def flickr_ids(rows: list[dict]) -> set[str]:
    """Mã ảnh Flickr nằm trong tên file ở Wikimedia, để không lấy lại cùng một ảnh."""
    return {i for r in rows for i in re.findall(r"(?<!\d)\d{9,11}(?!\d)", urllib.parse.unquote(r["page"]))}


class OpenverseCollector(Collector):
    def __init__(self, pipe, client: Client, out: Path = OUT, external: Path = EXT, pause: float = 1.0):
        super().__init__(pipe, out, external, client.get, pause)
        self.client, self.external, self.cache = client, external, out / "openverse"
        outside = read_csv(external / "sources.csv")
        self.blocked = {person(r["author"]) for r in outside}
        self.known = flickr_ids(outside + [r for r in read_csv(out / "sources.csv")
                                           if not r["file"].startswith("flickr_")])

    def page(self, query: str, number: int) -> dict:
        """Một trang kết quả. Trang đã xem được lưu lại nên chạy tiếp không tốn lượt."""
        # Mã băm giữ cho hai từ khóa khác nhau không bao giờ dùng chung file.
        slug = re.sub(r"[^a-z0-9]+", "_", query.lower()) + "_" + hashlib.sha256(query.encode()).hexdigest()[:8]
        path = self.cache / f"{slug}_{number}.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))
        params = dict(q=query, license="by,by-sa,cc0,pdm", source="flickr", page_size=PAGE_SIZE, page=number)
        data = json.loads(self.client.get(f"{API}?{urllib.parse.urlencode(params)}"))
        if not isinstance(data.get("results"), list):
            raise ValueError("Openverse trả về dữ liệu lạ")
        self.cache.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".tmp")
        part.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        part.replace(path)
        self.client.sleep(4 * self.pause)
        return data

    def add(self, item: dict) -> int:
        if person(item["author"]) in self.blocked or item["id"] in self.known:
            return 0
        data = self.fetch(item["url"])
        self.client.sleep(self.pause)
        return self.keep(dict(item, date=taken(data), retrieved=datetime.now(UTC).date().isoformat()), data)

    def note(self, table: str, fields: list[str], row: dict) -> None:
        if table == "sources.csv":  # thông tin đầy đủ ghi trước, bản rút gọn dùng chung với Wikimedia ghi sau
            super().note("openverse.csv", FIELDS, row)
        super().note(table, fields, row)

    def mark(self, key: str) -> None:
        self.seen.add(key)
        with self.seen_file.open("a", encoding="utf-8") as f:
            f.write(key + "\n")

    def run(self, queries=QUERIES, max_pages: int = 12) -> int:
        """Gom cho tới khi hết từ khóa hoặc phải dừng; luôn chia tập cho phần đã gom được."""
        bikes = failures = 0
        try:
            for q in queries:
                got = checked = 0
                for number in range(1, max_pages + 1):
                    try:
                        data = self.page(q, number)
                    except (OSError, ValueError) as e:
                        print(f"  lỗi khi tìm {q!r}: {e}")
                        failures += 1
                        if failures >= 3:
                            raise Stop("Lỗi mạng ba lần liền") from e
                        break
                    failures = 0
                    for r in data["results"]:
                        item = parse(r)
                        if item is None or (key := f"flickr:{item['id']}") in self.seen:
                            continue
                        try:
                            n = self.add(item)
                        except urllib.error.HTTPError as e:
                            print(f"  bỏ qua {item['page']}: {e}")
                            if e.code in (404, 410):  # ảnh đã bị gỡ, không thử lại nữa
                                self.mark(key)
                            continue
                        except (OSError, ValueError) as e:
                            failures += 1
                            print(f"  bỏ qua {item['page']}: {e}")
                            if failures >= 3:
                                raise Stop("Lỗi mạng ba lần liền") from e
                            continue
                        failures = 0
                        self.mark(key)
                        got, checked, bikes = got + n, checked + 1, bikes + n
                    if number >= data.get("page_count", 0):
                        break
                print(f"{q}: xem {checked} ảnh, thêm {got} xe (tổng {bikes}, "
                      f"đã tải {self.client.state['bytes'] / 1e6:.1f} MB)", flush=True)
        except Stop as e:
            print(f"Dừng: {e}. Chạy lại lệnh này để làm tiếp.")
        finally:
            self.split()
        return bikes

    def split(self) -> list[dict]:
        """Thêm ảnh mới vào splits.csv, không đổi dòng cũ."""
        path = self.out / "splits.csv"
        fixed = read_csv(path)
        have = {r["file"] for r in fixed}
        source = {r["file"]: r for r in read_csv(self.out / "sources.csv")}
        source |= {r["file"]: r for r in read_csv(self.out / "openverse.csv")}
        labelled = {r["file"] for r in read_csv(self.out / "labels.csv")}
        new = [r for f, r in source.items() if f in labelled and f not in have]
        old = [dict(source.get(r["file"], {}), **r) for r in fixed]
        rows = assign(new, old, read_csv(self.external / "sources.csv"))
        if rows:
            append_csv(path, ["file", "group", "split"], rows)
            dropped = sum(r["split"] == DROP for r in rows)
            print(f"Chia tập thêm {len(rows)} ảnh, trong đó bỏ {dropped} ảnh dính tới nhiều tập.")
        return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-mb", type=float, default=CAP / 1e6, help="trần dung lượng cộng dồn, không vượt được 100")
    a = p.parse_args()
    client = Client(OUT / "openverse" / "state.json", int(a.max_mb * 1e6))
    try:
        client.ready()  # chưa tới giờ thì dừng ngay, khỏi nạp mô hình
    except Stop as e:
        print(f"Dừng: {e}.")
        return
    n = OpenverseCollector(FloodPipeline(MODELS), client).run()
    print(f"Xong đợt này, thêm {n} xe. Đã tải cộng dồn {client.state['bytes'] / 1e6:.1f} MB.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
