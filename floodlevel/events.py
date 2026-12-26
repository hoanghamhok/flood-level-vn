"""Chia tập cho ảnh mới sao cho ảnh của cùng một trận ngập không nằm ở hai tập.

Hai ảnh được coi là có thể cùng trận ngập khi cùng tác giả, cùng nơi và thời gian không loại trừ nhau, hoặc cùng nước và
chụp cách nhau không quá 14 ngày. Thiếu ngày
chụp thì coi như có thể trùng: thà gom nhầm hai trận vào một nhóm còn hơn để lộ ảnh kiểm tra sang tập train.
Tập đã chốt trong splits.csv không bao giờ đổi; ảnh cùng trận với data/external luôn vào test.
"""
import re
import unicodedata
from datetime import date
from pathlib import Path
from urllib.parse import unquote

from .collect import append_csv, read_csv, split_of
from .prepare import UnionFind

AGENCIES = {"mehrnewsagency"}  # nhiều người chụp, nhiều nơi: cùng tên không có nghĩa là cùng trận ngập
DROP = "bỏ"  # dính tới nhiều tập đã chốt: không dùng ở tập nào
MAX_DAYS = 14
PLACES = {
    "hanoi": ["hanoi", "ha noi"], "hochiminh": ["saigon", "ho chi minh", "hcmc", "tphcm"], "hue": ["hue"],
    "hoian": ["hoi an"], "danang": ["da nang"], "quangngai": ["quang ngai"], "dalat": ["da lat"],
    "cantho": ["can tho"], "nhatrang": ["nha trang"], "bangkok": ["bangkok", "krung thep"], "pattaya": ["pattaya"],
    "phuket": ["phuket"], "chiangmai": ["chiang mai"], "ayutthaya": ["ayutthaya"], "jakarta": ["jakarta"],
    "bandung": ["bandung", "dayeuhkolot", "dayeukolot"], "semarang": ["semarang"], "surabaya": ["surabaya"],
    "aceh": ["aceh"], "manila": ["manila", "quezon city", "marikina", "pasig"], "bulacan": ["bulacan"],
    "laoag": ["laoag"], "kualalumpur": ["kuala lumpur"], "penang": ["penang", "george town"],
    "mumbai": ["mumbai", "bombay"], "chennai": ["chennai", "madras"], "kolkata": ["kolkata", "calcutta"],
    "delhi": ["delhi"], "kerala": ["kerala", "kochi"], "dhaka": ["dhaka"], "phnompenh": ["phnom penh"],
    "siemreap": ["siem reap", "kompong phluk"], "yangon": ["yangon", "rangoon"], "singapore": ["singapore"],
    "taipei": ["taipei"], "kaohsiung": ["kaohsiung"],
}


def simple(text: str) -> str:
    """Chữ thường, bỏ dấu, chỉ còn chữ cái, chữ số và khoảng trắng."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    return " ".join(re.sub(r"[^\w]|_", " ", "".join(c for c in text if not unicodedata.combining(c))).split())


def _pattern(name: str) -> re.Pattern:
    body = name.replace(" ", " ?")
    return re.compile(body if len(name) >= 6 else rf"\b{body}\b")  # tên ngắn (hue) phải đứng riêng


COUNTRIES = [
    "vietnam", "thailand", "indonesia", "malaysia", "philippines", "cambodia", "laos", "myanmar", "taiwan", "china",
    "india", "bangladesh", "pakistan", "nepal", "sri lanka", "japan", "nigeria", "cameroon", "benin", "togo", "ghana",
    "uganda", "kenya", "rwanda", "burundi", "tanzania", "mozambique", "madagascar", "congo", "senegal", "mali",
    "niger", "chad", "sudan", "ivory coast", "burkina faso", "brazil", "colombia", "peru", "ecuador", "argentina",
    "paraguay", "italy", "spain", "france", "germany", "greece", "iran", "australia",
]
PATTERNS = {place: [_pattern(n) for n in names] for place, names in PLACES.items()}


def person(name: str) -> str:
    """Tên tác giả để so sánh. Ảnh Flickr chép sang Wikimedia có thêm " from <nơi ở>" sau tên."""
    return re.sub(r"[\W_]", "", simple(re.sub(r"(?<=\S) from .*$", "", name)) or name.lower())


def describe(row: dict) -> dict:
    """Tác giả, nơi, ngày và năm của một ảnh, lấy từ phần mô tả do người đăng viết."""
    page = unquote(row.get("page", "")).split("File:")[-1] if "File:" in unquote(row.get("page", "")) else ""
    text = " | ".join([row.get("title", ""), row.get("tags", ""), row.get("group", ""), page])
    clean = simple(text)
    taken = date.fromisoformat(row["date"][:10]) if row.get("date") else None
    years = {taken.year} if taken else {int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d\d(?!\d)", text)}
    return dict(who=person(row.get("author", "")), date=taken, years=years,
                countries={c for c in COUNTRIES if re.search(rf"\b{c}\b", clean)},
                places={k for k, ps in PATTERNS.items() if any(p.search(clean) for p in ps)})


def same_event(a: dict, b: dict) -> bool:
    if a["who"] and a["who"] == b["who"] and a["who"] not in AGENCIES:
        return True
    near = a["date"] and b["date"] and abs((a["date"] - b["date"]).days) <= MAX_DAYS
    if near and a["countries"] & b["countries"]:
        return True
    if not a["places"] & b["places"]:
        return False
    if a["date"] and b["date"]:
        return near
    return not a["years"] or not b["years"] or bool(a["years"] & b["years"])


def assign(new: list[dict], fixed: list[dict], external: list[dict]) -> list[dict]:
    """Nhóm và tập cho các ảnh mới. `fixed` là ảnh đã chốt (có `split`), `external` là tập kiểm tra độc lập."""
    known = [(describe(r), r["split"]) for r in fixed if r["split"] != DROP]
    known += [(describe(r), "test") for r in external]
    info = [describe(r) for r in new]
    links = [{split for other, split in known if same_event(d, other)} for d in info]
    groups = UnionFind(len(new))
    free = [i for i, s in enumerate(links) if len(s) < 2]
    for n, i in enumerate(free):
        for j in free[n + 1:]:
            if same_event(info[i], info[j]):
                groups.union(i, j)
    members: dict[int, list[int]] = {}
    for i in range(len(new)):
        members.setdefault(groups.find(i), []).append(i)
    out: list[dict] = [{}] * len(new)
    for ids in members.values():
        name = min(new[i]["author"] + (f" {new[i]['date'][:10]}" if info[i]["who"] in AGENCIES else "") for i in ids)
        splits = set().union(*(links[i] for i in ids))
        split = DROP if len(splits) > 1 else splits.pop() if splits else split_of(name)
        for i in ids:
            out[i] = dict(file=new[i]["file"], group=name, split=split)
    return out


def add_splits(out: Path, external: Path) -> list[dict]:
    """Thêm ảnh mới vào splits.csv, không đổi dòng cũ."""
    path = out / "splits.csv"
    fixed = read_csv(path)
    have = {r["file"] for r in fixed}
    source = {r["file"]: r for r in read_csv(out / "sources.csv")}
    for table in ("openverse.csv", "commons.csv"):  # có thêm ngày chụp và mô tả
        source |= {r["file"]: r for r in read_csv(out / table)}
    labelled = {r["file"] for r in read_csv(out / "labels.csv")}
    new = [r for f, r in source.items() if f in labelled and f not in have]
    rows = assign(new, [dict(source.get(r["file"], {}), **r) for r in fixed], read_csv(external / "sources.csv"))
    if rows:
        append_csv(path, ["file", "group", "split"], rows)
        dropped = sum(r["split"] == DROP for r in rows)
        print(f"Chia tập thêm {len(rows)} ảnh, trong đó bỏ {dropped} ảnh dính tới nhiều tập.")
    return rows
