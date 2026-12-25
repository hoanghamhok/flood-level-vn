"""Gom ảnh xe máy ngập từ Wikimedia Commons để gán nhãn.

python -m floodlevel.collect --limit 200    gom thêm khoảng 200 xe máy rồi dừng

Chỉ lấy ảnh phạm vi công cộng, CC0, CC BY, CC BY-SA và ghi nguồn từng ảnh. Chạy lại thì làm tiếp từ chỗ cũ.
Bỏ ảnh của các tác giả đã có trong data/external: tập đó chỉ dùng để kiểm tra, không được lẫn vào train.
"""
import argparse
import csv
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .external import EXT
from .paths import MODELS, ROOT
from .pipeline import FloodPipeline, lower_part_visible, pad_box
from .prepare import dhash

OUT = ROOT / "data" / "motorbike"
API = "https://commons.wikimedia.org/w/api.php"
AGENT = "flood-photo-collector/0.1 (python-urllib)"  # tên chung, không kèm thông tin cá nhân
MOTORBIKE = 3  # mã lớp COCO
MAX_WAIT = 60
MIN_SCORE, MIN_SIDE, MAX_PER_PHOTO, MAX_BITS = 0.5, 60, 6, 20
# deepcat tìm theo thể loại ảnh (gồm thể loại con), ít lạc đề hơn tìm chữ "flood" trong phần mô tả.
QUERIES = [
    'motorcycle deepcat:"Floods by country"', 'motorbike deepcat:"Floods by country"',
    'street deepcat:"Floods in Vietnam"', 'street deepcat:"Floods in Thailand"',
    'street deepcat:"Floods in Indonesia"', 'street deepcat:"Floods in India"',
    'street deepcat:"Floods in Bangladesh"', 'deepcat:"Floods in Malaysia"',
    'flood motorcycle -"flood control"', "flood motorbike", "flooded street motorcycle", "flood scooter",
    "banjir motor", "ngập xe máy", "ngập đường", "flood street Vietnam", "flood Hanoi", "flood Ho Chi Minh City",
    "flood Saigon",
    "flood Hue", "flood Hoi An", "flood street Thailand", "flood Bangkok", "น้ำท่วม ถนน", "banjir jalan",
    "flood Jakarta", "banjir Semarang", "banjir Malaysia", "flood street Philippines", "flood Manila", "baha kalsada",
    "flood street India", "waterlogging", "flood Mumbai", "flood Chennai", "flood Kerala", "flood Dhaka",
    "flood Cambodia street", "flood Myanmar street", "flood Taiwan street", "monsoon street motorcycle",
]
META = "LicenseShortName|LicenseUrl|Artist|DateTimeOriginal|ImageDescription|Categories"
SOURCE_FIELDS = ["file", "license", "author", "page"]
LABEL_FIELDS = ["file", "kind", "x1", "y1", "x2", "y2", "level", "labeler", "review"]


def allowed(license_name: str) -> bool:
    """Loại các giấy phép cấm sửa đổi (ND) hoặc cấm thương mại (NC)."""
    s = license_name.strip().lower()
    return bool(re.match(r"(public domain|pd\b|cc0|cc by(-sa)? \d)", s))


def plain(text: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == tries - 1:
                raise
            wait = e.headers.get("Retry-After") or ""
            wait = int(wait) if wait.isdigit() else 5 * (attempt + 1)
            if wait > MAX_WAIT:  # máy chủ bắt chờ lâu: bỏ ảnh này, lần chạy sau thử lại
                raise
            time.sleep(wait)
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise AssertionError


def ask(url: str, fetch=get, tries: int = 6) -> dict:
    """Gọi API. Khi quá tải, Wikimedia vẫn trả HTTP 200 kèm "error", nên phải tự chờ rồi thử lại."""
    for attempt in range(tries):
        data = json.loads(fetch(url))
        if "error" not in data:
            return data
        if attempt < tries - 1:
            time.sleep(5 * (attempt + 1))
    raise OSError(f"API báo lỗi: {data['error'].get('code')}")


def thumb(info: dict) -> str | None:
    """Đường dẫn ảnh thu nhỏ. Ảnh gốc không quá 1280 thì API trả thẳng ảnh gốc, mà Wikimedia chặn tải ảnh gốc
    hàng loạt và yêu cầu dùng các cỡ chuẩn, nên tự chọn cỡ 960 hoặc 500."""
    url = info["thumburl"].split("?")[0]
    if "/thumb/" in url or "upload.wikimedia.org/wikipedia/commons/" not in url:
        return url
    size = next((s for s in (960, 500) if s < info["width"]), None)
    if size is None:
        return None
    path = url.split("/wikipedia/commons/")[1]
    return f"https://thumb.wikimedia.org/wikipedia/commons/thumb/{path}/{size}px-{path.rsplit('/', 1)[-1]}"


def parse_page(page: dict) -> dict | None:
    """Rút thông tin cần dùng từ một kết quả của API; None nếu không được phép dùng hoặc quá nhỏ."""
    info = (page.get("imageinfo") or [{}])[0]
    meta = {k: plain(str(v.get("value", ""))) for k, v in info.get("extmetadata", {}).items()}
    if info.get("mime") not in ("image/jpeg", "image/png") or info.get("width", 0) < 500:
        return None
    if not allowed(meta.get("LicenseShortName", "")) or not meta.get("Artist"):
        return None
    url = thumb(info)
    if url is None:
        return None
    day = re.match(r"\d{4}-\d\d-\d\d", meta.get("DateTimeOriginal", ""))
    return dict(id=str(page["pageid"]), url=url, page=info["descriptionurl"], license=meta["LicenseShortName"],
                author=meta["Artist"], license_url=meta.get("LicenseUrl", ""), date=day[0] if day else "",
                title=meta.get("ImageDescription", "")[:300], tags=meta.get("Categories", ""))


def search(query: str, most: int, fetch=get):
    """Trả lần lượt (mã trang, thông tin ảnh hoặc None)."""
    params = dict(action="query", format="json", formatversion=2, generator="search", gsrnamespace=6,
                  gsrsearch=f"{query} filetype:bitmap", gsrlimit=50, prop="imageinfo",
                  iiprop="url|extmetadata|size|mime", iiurlwidth=1280,
                  iiextmetadatafilter=META)
    seen = 0
    while seen < most:
        data = ask(f"{API}?{urllib.parse.urlencode(params)}", fetch)
        pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        for p in pages:
            yield str(p["pageid"]), parse_page(p)
        seen += len(pages)
        if "continue" not in data or not pages:
            return
        params |= data["continue"]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(rows)


def find_bikes(detector, img: np.ndarray) -> list[list[int]]:
    """Khung các xe máy đủ lớn, rõ, thấy được phần dưới."""
    h, w = img.shape[:2]
    found = detector(img)
    raw = [d[2] for d in found]
    bikes = [(score, pad_box(box, w, h)) for i, (cls, score, box) in enumerate(found)
             if cls == MOTORBIKE and score >= MIN_SCORE and min(box[2] - box[0], box[3] - box[1]) >= MIN_SIDE
             and lower_part_visible(i, raw, w, h)]
    return [b for _, b in sorted(bikes, key=lambda x: -x[0])[:MAX_PER_PHOTO]]


def hash_file(path: Path) -> np.ndarray:
    return dhash(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE))


class Collector:
    def __init__(self, pipe, out: Path = OUT, external: Path = EXT, fetch=get, pause: float = 0.5):
        self.pipe, self.out, self.fetch, self.pause = pipe, out, fetch, pause
        self.images = out / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.seen_file = out / "seen.txt"
        self.seen = set(self.seen_file.read_text("utf-8").split()) if self.seen_file.exists() else set()
        self.blocked = {r["author"] for r in read_csv(external / "sources.csv")}
        # Ảnh chưa có dòng nhãn là ảnh ghi dở khi bị ngắt: bỏ qua để lần này làm lại.
        done = {r["file"] for r in read_csv(out / "labels.csv")}
        ready = [p for p in sorted(self.images.iterdir()) if p.name in done]
        outside = sorted((external / "images").iterdir()) if (external / "images").exists() else []
        self.hashes = [hash_file(p) for p in outside + ready]
        self.bytes = 0

    def duplicate(self, h: np.ndarray) -> bool:
        return any(int(np.unpackbits(h ^ other).sum()) <= MAX_BITS for other in self.hashes)

    def add(self, item: dict) -> int:
        """Tải một ảnh; giữ lại nếu có xe máy dùng được. Trả về số xe."""
        if item["author"] in self.blocked:
            return 0
        data = self.fetch(item["url"])
        self.bytes += len(data)
        return self.keep(item, data)

    def keep(self, item: dict, data: bytes) -> int:
        """Lưu ảnh đã tải nếu có xe máy dùng được. Dòng nhãn được ghi sau cùng, nên có nhãn nghĩa là đã ghi đủ."""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return 0
        if max(img.shape[:2]) > 1280:
            k = 1280 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h = dhash(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        boxes = [] if self.duplicate(h) else find_bikes(self.pipe.detector, img)
        if not boxes:
            return 0
        name = item.get("file") or f"commons_{item['id']}.jpg"
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(self.images / name)
        self.hashes.append(h)
        # Nhãn nháp của mô hình ô tô hay báo thấp với xe máy, nên trang duyệt không hiện nó ra.
        levels = self.pipe.classify([img[y1:y2, x1:x2] for x1, y1, x2, y2 in boxes]).argmax(1).clip(max=2)
        self.note("sources.csv", SOURCE_FIELDS, dict(item, file=name))
        append_csv(self.out / "labels.csv", LABEL_FIELDS,
                   [dict(zip(LABEL_FIELDS, [name, "xe máy", *b, int(lv), "model-draft", ""], strict=True))
                    for b, lv in zip(boxes, levels, strict=True)])
        return len(boxes)

    def note(self, table: str, fields: list[str], row: dict) -> None:
        """Ghi một dòng cho ảnh, trừ khi đã có từ lần chạy bị ngắt."""
        path = self.out / table
        if all(r["file"] != row["file"] for r in read_csv(path)):
            append_csv(path, fields, [{k: row[k] for k in fields}])

    def mark(self, key: str) -> None:
        self.seen.add(key)
        with self.seen_file.open("a", encoding="utf-8") as f:
            f.write(key + "\n")

    def run(self, limit: int, per_query: int = 300, queries=QUERIES) -> int:
        bikes = 0
        for q in queries:
            got = checked = 0
            try:
                for key, item in search(q, per_query, self.fetch):
                    if key in self.seen:
                        continue
                    if item:
                        try:
                            got += self.add(item)
                            checked += 1
                        except (OSError, ValueError) as e:
                            print(f"  bỏ qua {item['page']}: {e}")
                            continue
                        time.sleep(self.pause)
                    self.mark(key)
                    if bikes + got >= limit:
                        break
            except (OSError, ValueError) as e:
                print(f"  lỗi khi tìm {q!r}: {e}")
            bikes += got
            print(f"{q}: xem {checked} ảnh, thêm {got} xe (tổng {bikes}, đã tải {self.bytes / 1e6:.0f} MB)", flush=True)
            if bikes >= limit:
                break
        return bikes


def split_of(author: str) -> str:
    """Mọi ảnh của một tác giả nằm trong một tập, và gom thêm ảnh thì tập cũ không đổi."""
    k = int(hashlib.sha256(author.encode()).hexdigest(), 16) % 100
    return "test" if k < 25 else "val" if k < 40 else "train"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=200, help="số xe máy cần thêm trong đợt này")
    p.add_argument("--per-query", type=int, default=300, help="số ảnh tối đa xem cho mỗi từ khóa")
    a = p.parse_args()
    n = Collector(FloodPipeline(MODELS)).run(a.limit, a.per_query)
    print(f"Xong, thêm {n} xe. Duyệt nhãn: python -m floodlevel.review --folder data/motorbike")
    if n < a.limit:
        print("Đã hết từ khóa mà chưa đủ số lượng.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
