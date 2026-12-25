"""Rà các thể loại lũ lụt trên Wikimedia Commons, tiết kiệm dung lượng.

python -m floodlevel.commons --max-mb 100    rà tới khi hết thể loại hoặc đủ trần của đợt

Dò xe máy trên ảnh 330 px trước, có xe mới tải ảnh lớn. Ghi ngày chụp, mô tả và thể loại để xếp nhóm trận ngập.
"""
import argparse
import re
import sys
import urllib.error
from pathlib import Path

import cv2
import numpy as np

from .collect import MOTORBIKE, OUT, Collector, read_csv, search
from .events import add_splits, person
from .external import EXT
from .openverse import Client, Stop
from .paths import MODELS
from .pipeline import FloodPipeline

FIELDS = ["file", "license", "license_url", "author", "page", "title", "tags", "date"]
SCAN_SCORE = 0.2  # thấp hơn ngưỡng giữ ảnh, vì xe trên ảnh nhỏ khó nhận hơn
# Một người đăng hàng chục nghìn ảnh Philippines dưới vài tên. Ảnh của họ đã nằm ở test nên không thêm được cho train.
SKIP = ("judgefloro", "florentinofloro", "jfvelasquezfloro", "fbenjr123")
PLACES = [
    "Floods in Vietnam", "Floods in Thailand", "Floods in Malaysia", "Floods in Indonesia", "Floods in Cambodia",
    "Floods in Laos", "Floods in Myanmar", "Floods in Taiwan", "Flooded roads in Asia", "Flooded roads in Africa",
    "Flooded streets", "Floods in Bangladesh", "Floods in India", "Floods in Pakistan", "Floods in Nepal",
    "Floods in Sri Lanka", "Vehicles fording", "Water bogging", "Floods in Cameroon", "Floods in Nigeria",
    "Floods in Benin", "Floods in Uganda", "Floods in Kenya", "Floods in Colombia", "Floods in Brazil",
    "Flooded roads", "Floods in China", "Floods in Italy", "Floods in Africa",
]


class CommonsCollector(Collector):
    def __init__(self, pipe, client: Client, out: Path = OUT, external: Path = EXT, pause: float = 0.4):
        super().__init__(pipe, out, external, client.get, pause)
        self.client, self.external = client, external
        self.blocked = {person(r["author"]) for r in read_csv(external / "sources.csv")}

    def has_bike(self, item: dict) -> bool:
        data = self.fetch(re.sub(r"/\d+px-(?=[^/]*$)", "/330px-", item["url"]))
        self.client.sleep(self.pause)
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return img is not None and any(c == MOTORBIKE and s >= SCAN_SCORE for c, s, _ in self.pipe.detector(img))

    def add(self, item: dict) -> int:
        who = person(item["author"])
        if who in self.blocked or any(s in who for s in SKIP) or not self.has_bike(item):
            return 0
        data = self.fetch(item["url"])
        self.client.sleep(self.pause)
        return self.keep(item, data)

    def note(self, table: str, fields: list[str], row: dict) -> None:
        if table == "sources.csv":
            super().note("commons.csv", FIELDS, row)
        super().note(table, fields, row)

    def run(self, places=PLACES, per_place: int = 1200) -> int:
        bikes = failures = 0
        try:
            for place in places:
                got = checked = 0
                try:
                    for key, item in search(f'deepcat:"{place}"', per_place, self.fetch):
                        if key in self.seen:
                            continue
                        if item:
                            try:
                                n = self.add(item)
                            except (OSError, ValueError) as e:
                                print(f"  bỏ qua {item['page']}: {e}")
                                failures += not isinstance(e, urllib.error.HTTPError)
                                if failures >= 5:
                                    raise Stop("Lỗi mạng năm lần liền") from e
                                continue
                            failures = 0
                            got, checked, bikes = got + n, checked + 1, bikes + n
                        self.mark(key)
                except (OSError, ValueError) as e:
                    print(f"  lỗi khi tìm {place!r}: {e}")
                print(f"{place}: xem {checked} ảnh, thêm {got} xe (tổng {bikes}, "
                      f"đã tải {self.client.state['bytes'] / 1e6:.1f} MB)", flush=True)
        except Stop as e:
            print(f"Dừng: {e}. Chạy lại lệnh này để làm tiếp.")
        finally:
            add_splits(self.out, self.external)
        return bikes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max-mb", type=float, default=100, help="trần dung lượng của đợt, không vượt được 100")
    p.add_argument("--round", default="1", help="tên đợt; mỗi đợt có trần dung lượng riêng")
    a = p.parse_args()
    client = Client(OUT / "commons" / f"state-{a.round}.json", int(a.max_mb * 1e6))
    n = CommonsCollector(FloodPipeline(MODELS), client).run()
    print(f"Xong, thêm {n} xe. Đợt này đã tải {client.state['bytes'] / 1e6:.1f} MB.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
