"""Bước 1: kiểm tra ảnh, tìm ảnh gần trùng, chia tập theo ảnh gốc, tạo cache.

Tập chia sẵn của tác giả đặt nhiều ảnh cắt từ CÙNG một ảnh gốc vào cả train lẫn
test. Ở đây mọi ảnh cắt chung ảnh gốc (hoặc gần trùng nhau) nằm trọn trong một tập.
"""
import json
import re
import zipfile

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .paths import INTERIM, RAW, REPORTS

SIZE = 256
SEED = 42
NAME = re.compile(r"^(?P<src>.+)-Level(?P<level>\d)(?:_(?P<crop>\d+))?$")


def parse_name(stem: str) -> tuple[str, int]:
    m = NAME.match(stem)
    if not m:
        raise ValueError(f"Tên file lạ: {stem}")
    return m["src"], int(m["level"])


def dhash(gray: np.ndarray, n: int = 16) -> np.ndarray:
    small = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def near_duplicates(hashes: np.ndarray, max_bits: int) -> list[tuple[int, int]]:
    """Các cặp ảnh có khoảng cách Hamming của dHash 256 bit <= max_bits."""
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
    pairs = []
    for i in range(len(hashes) - 1):
        dist = popcount[hashes[i + 1 :] ^ hashes[i]].sum(1)
        pairs += [(i, i + 1 + int(j)) for j in np.flatnonzero(dist <= max_bits)]
    return pairs


def grouped_split(df: pd.DataFrame) -> pd.Series:
    """70/15/15, giữ tỷ lệ lớp và không tách nhóm."""
    split = pd.Series("train", index=df.index)
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(folds.split(df, df.level, df.group)):
        if k < 6:
            split.iloc[idx] = "test" if k < 3 else "val"
    return split


def main(max_bits: int = 20) -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    official = {}
    for name in ("train", "val", "test"):
        for line in (RAW / f"{name}.txt").read_text().splitlines():
            if line.strip():
                official[line.strip().replace("\\", "/").split("/")[-1]] = name

    rows, hashes, images, unreadable, extra = [], [], [], [], 0
    with zipfile.ZipFile(RAW / "flooded_cars.zip") as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        for n in names:
            img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                unreadable.append(n)
                continue
            fname = n.split("/")[-1]
            if fname not in official:  # 412 ảnh mức 0 thừa, tác giả không dùng
                extra += 1
                continue
            src, level = parse_name(fname.rsplit(".", 1)[0])
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            rows.append(
                dict(file=n, source=src, level=level, height=img.shape[0], width=img.shape[1],
                     brightness=gray.mean(), sharpness=cv2.Laplacian(gray, cv2.CV_64F).var(),
                     official_split=official[fname])
            )
            hashes.append(dhash(gray))
            small = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            images.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))

    df = pd.DataFrame(rows)
    pairs = near_duplicates(np.stack(hashes), max_bits)
    uf = UnionFind(len(df))
    for idx in df.groupby("source").indices.values():
        for j in idx[1:]:
            uf.union(int(idx[0]), int(j))
    cross = [(a, b) for a, b in pairs if df.source[a] != df.source[b]]
    for a, b in cross:
        uf.union(a, b)
    df["group"] = [uf.find(i) for i in range(len(df))]
    df["split"] = grouped_split(df)

    train_src = set(df[df.official_split == "train"].source)
    leak = {s: float(df[df.official_split == s].source.isin(train_src).mean()) for s in ("val", "test")}
    summary = dict(
        images=len(df), unreadable=len(unreadable), extra_not_in_official_list=extra, sources=int(df.source.nunique()),
        groups=int(df.group.nunique()), near_duplicate_pairs_across_sources=len(cross),
        conflicting_label_pairs=int(sum(df.level[a] != df.level[b] for a, b in cross)),
        official_leakage=leak,
        class_counts={k: v.value_counts().sort_index().to_dict() for k, v in df.groupby("split")["level"]},
    )
    np.save(INTERIM / "images_256.npy", np.stack(images))
    df.to_csv(INTERIM / "manifest.csv", index=False)
    pd.DataFrame([(df.file[a], df.file[b], df.level[a], df.level[b]) for a, b in cross],
                 columns=["a", "b", "level_a", "level_b"]).to_csv(INTERIM / "near_duplicates.csv", index=False)
    (REPORTS / "data_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
