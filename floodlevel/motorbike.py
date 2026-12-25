"""Phân mức ngập cho xe máy, 3 mức: 0 không ngập, 1 chỉ ngập lốp, 2 từ vành trở lên.

python -m floodlevel.motorbike           thử các cấu hình đã chốt, chọn theo val, xét tiêu chí
python -m floodlevel.motorbike --test    chấm một lần trên test và ảnh Việt Nam, chỉ khi val đã đạt

Nhãn người duyệt (cột `review`) luôn được ưu tiên. Xe chưa ai duyệt thì dùng nhãn trong claude_labels.csv nếu có; báo
cáo ghi rõ số nhãn mỗi nguồn. Không bao giờ dùng dự đoán của mô hình (cột `level`) làm nhãn. Ảnh Việt Nam trong
data/external không bao giờ được dùng để train.
"""
import argparse
import json
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from .augment import augment
from .collect import OUT, split_of
from .external import EXT
from .metrics import summarize
from .models import FloodNet, load_checkpoint
from .paths import MODELS, REPORTS
from .prepare import SIZE as CACHE
from .train import Trainer, predict, seed_all

LEVELS, SIZE, BATCH = 3, 224, 32
CAR = "convnext_tiny-softmax-split-s0"
MODEL, REPORT = MODELS / "motorbike.pt", REPORTS / "motorbike.json"
MIN_TRAIN = 100
# Tiêu chí bật tính năng xe máy, chốt trước khi train: docs/TIEU_CHI_XE_MAY.md. Không nới sau khi thấy điểm.
MIN_PER_LEVEL, MIN_GROUPS, MIN_F1, MIN_RECALL, MAX_DROP = 10, 3, 0.65, 0.5, 0.15
GRID = [(lr, epochs) for lr in (3e-5, 1e-4) for epochs in (15, 30)]
SEEDS = (0, 1, 2)


def to_three(level):
    """Nhãn 5 mức cũ -> 3 mức: mức 2, 3, 4 gộp thành một."""
    return np.minimum(np.asarray(level, dtype=int), LEVELS - 1)


def merge(prob: np.ndarray) -> np.ndarray:
    """Xác suất 5 mức của mô hình ô tô -> 3 mức."""
    return np.column_stack([prob[:, 0], prob[:, 1], prob[:, 2:].sum(1)])


BOX = ["file", "x1", "y1", "x2", "y2"]


def load_labels(folder) -> pd.DataFrame:
    """Các xe máy đã có nhãn, kèm mức, nguồn nhãn (người, claude) và tập."""
    df = pd.read_csv(folder / "labels.csv", dtype={"review": str})
    df = df[df.kind == "xe máy"].assign(source="người")
    df["review"] = df.review.fillna("")
    drafts = folder / "claude_labels.csv"
    if drafts.exists():
        extra = pd.read_csv(drafts, dtype={"label": str}).set_index(BOX).label
        found = pd.Series(extra.reindex(pd.MultiIndex.from_frame(df[BOX])).values, index=df.index)
        empty = (df.review == "") & found.notna()
        df.loc[empty, "review"], df.loc[empty, "source"] = found[empty], "claude"
    df = df[df.review.isin(list("01234"))]
    fixed = folder / "splits.csv"
    if fixed.exists():  # tập đã chốt trước khi train
        table = pd.read_csv(fixed).set_index("file")
        split = df.file.map(table.split)
        df = df.assign(group=df.file.map(table.group) if "group" in table else df.file)
        if split.isna().any():
            raise ValueError(f"Ảnh chưa được chia tập: {sorted(set(df.file[split.isna()]))}")
    else:
        author = df.file.map(pd.read_csv(folder / "sources.csv").set_index("file").author)
        split, df = author.map(split_of), df.assign(group=author)
    return df.assign(level=to_three(df.review.astype(int)), split=split).reset_index(drop=True)


def load_crops(df: pd.DataFrame, folder) -> torch.Tensor:
    out = []
    for r in df.itertuples():
        img = cv2.imdecode(np.fromfile(folder / "images" / r.file, np.uint8), cv2.IMREAD_COLOR)
        crop = cv2.resize(img[r.y1 : r.y2, r.x1 : r.x2], (CACHE, CACHE), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def from_car(car: FloodNet, backbone: str) -> FloodNet:
    """Giữ toàn bộ thân mạng; đầu ra mới bắt đầu từ các dòng tương ứng của đầu ra ô tô."""
    old = car.net.classifier[-1]
    model = FloodNet(backbone, "softmax", pretrained=False, classes=LEVELS)
    state = {k: v for k, v in car.state_dict().items() if not k.startswith("net.classifier.2.")}
    model.load_state_dict(state, strict=False)
    new = model.net.classifier[-1]
    with torch.no_grad():
        for a, b in ((new.weight, old.weight), (new.bias, old.bias)):
            a.copy_(torch.cat([b[:2], b[2:].mean(0, keepdim=True)]))
    return model


def train(model, x, y, epochs: int, lr: float, batch: int = BATCH) -> None:
    batch = min(batch, len(x))
    steps = len(x) // batch
    total = max(1, epochs * steps)
    trainer = Trainer(model, y, lr, total, max(1, total // 10), 0.05, LEVELS)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=x.device)[: steps * batch].split(batch):
            trainer.step(augment(x[idx].float() / 255, SIZE), y[idx])


def score(y, pred) -> dict:
    """Điểm kèm ma trận nhầm lẫn: hàng là nhãn, cột là mô hình đoán."""
    return dict(**summarize(y, pred, classes=LEVELS),
                confusion=confusion_matrix(y, pred, labels=range(LEVELS)).tolist())


def macro_f1(y, pred) -> float:
    """Như f1_score(average="macro") của sklearn, nhưng đủ nhanh để tính hàng nghìn lần khi bootstrap."""
    m = np.bincount(np.asarray(y) * LEVELS + pred, minlength=LEVELS**2).reshape(LEVELS, LEVELS)
    return float((2 * m.diagonal() / np.maximum(m.sum(0) + m.sum(1), 1)).mean())


def lead(y, pred, other, groups, n: int = 2000) -> list[float]:
    """Khoảng tin cậy 90% của phần macro-F1 hơn `other`, lấy mẫu lại theo nhóm trận ngập."""
    y, pred, other, groups = map(np.asarray, (y, pred, other, groups))
    rng = np.random.default_rng(0)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    diff = []
    for _ in range(n):
        i = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        diff.append(macro_f1(y[i], pred[i]) - macro_f1(y[i], other[i]))
    return [float(v) for v in np.percentile(diff, [5, 95])]


def enough(y, groups) -> bool:
    """Mỗi mức có đủ xe, từ đủ nhiều trận ngập, để điểm có ý nghĩa."""
    y, groups = np.asarray(y), np.asarray(groups)
    return all((y == k).sum() >= MIN_PER_LEVEL and len(set(groups[y == k])) >= MIN_GROUPS for k in range(LEVELS))


def gate(y, pred, car, common: int, groups, val_f1: float | None = None) -> dict:
    """Xét mô hình theo docs/TIEU_CHI_XE_MAY.md. `val_f1` chỉ truyền khi xét test."""
    y, pred = np.asarray(y), np.asarray(pred)
    recall = [float((pred[y == k] == k).mean()) if (y == k).any() else 0.0 for k in range(LEVELS)]
    over_car, over_common = lead(y, pred, car, groups), lead(y, pred, np.full(len(y), common), groups)
    checks = dict(enough_data=enough(y, groups), macro_f1=macro_f1(y, pred) >= MIN_F1,
                  recall=min(recall) >= MIN_RECALL, beats_car=over_car[0] > 0, beats_common=over_common[0] > 0)
    if val_f1 is not None:
        checks["close_to_val"] = val_f1 - macro_f1(y, pred) <= MAX_DROP
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(passed=all(checks.values()), checks=checks, macro_f1=float(macro_f1(y, pred)), recall=recall,
                lead_over_car_ci90=over_car, lead_over_common_ci90=over_common)


def compare(df, folder, car, bike, dev, common: int | None = None, val_f1: float | None = None) -> dict:
    """Mô hình xe máy so với mô hình ô tô gộp mức và so với luôn đoán mức hay gặp nhất."""
    if not len(df):
        return dict(n=0)
    x, y = load_crops(df, folder).to(dev), df.level.values
    out = dict(n=len(y), counts=np.bincount(y, minlength=LEVELS).tolist(), photos=int(df.file.nunique()),
               label_sources=df.source.value_counts().to_dict(),
               always_most_common=float(np.bincount(y).max() / len(y)),
               car_model=score(y, merge(predict(car, x, SIZE)).argmax(1)))
    if bike is not None:
        pred = predict(bike, x, SIZE).argmax(1)
        out["motorbike_model"] = score(y, pred)
        if common is not None:
            out["gate"] = gate(y, pred, merge(predict(car, x, SIZE)).argmax(1), common, df.group.values, val_f1)
    return out


def select(tr, va, car, backbone: str, dev) -> tuple[FloodNet, dict, list[dict]]:
    """Train mọi cấu hình đã chốt; chọn theo macro-F1 trung bình các seed trên val, trả về mô hình của seed đầu."""
    x, y = load_crops(tr, OUT).to(dev), torch.tensor(tr.level.values, device=dev)
    xva, runs, best = load_crops(va, OUT).to(dev), [], None
    for lr, epochs in GRID:
        f1, first = [], None
        for seed in SEEDS:
            seed_all(seed)
            bike = from_car(car, backbone).to(dev)
            train(bike, x, y, epochs, lr)
            f1.append(macro_f1(va.level.values, predict(bike, xva, SIZE).argmax(1)))
            first = first or bike.cpu()
        runs.append(dict(lr=lr, epochs=epochs, seed=SEEDS[0], val_macro_f1=f1, mean=float(np.mean(f1))))
        print(json.dumps(runs[-1]), flush=True)
        if best is None or runs[-1]["mean"] > best[1]["mean"]:
            best = first, runs[-1]
    return best[0].to(dev), best[1], runs


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true", help="chấm trên test, chỉ chạy sau khi đã chốt mô hình")
    a = p.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    car, ckpt = load_checkpoint(MODELS / f"{CAR}.pt", dev)
    report = json.loads(REPORT.read_text("utf-8")) if REPORT.exists() else {}

    if a.test:
        val = report.get("val", {})
        if not MODEL.exists() or not val.get("gate", {}).get("passed") or "test" in report:
            print("Không chạy test: chưa có mô hình đạt tiêu chí trên val, hoặc đã chạy test cho mô hình này rồi.")
            return 1
        bike = load_checkpoint(MODEL, dev)[0]
        df = load_labels(OUT)
        report["test"] = compare(df[df.split == "test"], OUT, car, bike, dev, report["common"], val["gate"]["macro_f1"])
        report["vietnam"] = compare(load_labels(EXT), EXT, car, bike, dev)
    else:
        if not (OUT / "labels.csv").exists():
            print("Chưa có ảnh xe máy. Chạy: python -m floodlevel.collect")
            return 1
        df = load_labels(OUT)
        print(pd.crosstab(df.split, df.level).to_string())
        tr, va = df[df.split == "train"], df[df.split == "val"]
        if len(tr) < MIN_TRAIN or tr.level.nunique() < LEVELS or not len(va):
            print(f"Chưa đủ nhãn: cần ít nhất {MIN_TRAIN} xe train đủ 3 mức và có xe val. Hãy gom và duyệt thêm.")
            return 1
        bike, chosen, runs = select(tr, va, car, ckpt["config"]["backbone"], dev)
        config = dict(backbone=ckpt["config"]["backbone"], head="softmax", classes=LEVELS, size=SIZE, start=CAR,
                      **{k: chosen[k] for k in ("lr", "epochs", "seed")})
        torch.save(dict(state={k: v.cpu() for k, v in bike.state_dict().items()}, config=config), MODEL)
        # Mô hình mới thì điểm test cũ không còn đúng.
        common = int(tr.level.mode()[0])
        report = dict(config=config, train=len(tr), train_counts=np.bincount(tr.level, minlength=LEVELS).tolist(),
                      common=common, runs=runs, val=compare(va, OUT, car, bike, dev, common))
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
