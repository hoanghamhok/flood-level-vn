"""Cần bao nhiêu nhãn? Train lại với ít ảnh hơn rồi xem điểm tăng thế nào.

python -m floodlevel.label_curve

Lấy mẫu theo nguồn ảnh, chấm trên val bằng mô hình ở bước cuối (không chọn epoch đẹp nhất), không dùng tập test.
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .augment import augment
from .metrics import summarize
from .models import FloodNet
from .paths import FIGURES, INTERIM, REPORTS
from .train import Trainer, load_split, predict, seed_all

BACKBONE, BATCH, SIZE, LR = "convnext_tiny", 32, 224, 2e-4
FRACTIONS, SEEDS = (0.05, 0.10, 0.25, 0.50), (0, 1, 2)
MIN_STEPS, EPOCHS = 300, 15  # ít ảnh thì lặp nhiều vòng hơn, để không thua chỉ vì học quá ngắn
OUT = REPORTS / "label_curve.json"


def subset(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """Lấy từng nhóm ảnh trọn vẹn đến khi đủ số lượng. Cùng seed thì tập nhỏ nằm trong tập lớn."""
    train = df[df.split == "train"]
    order = np.random.default_rng(seed).permutation(train.group.unique())
    size = train.group.value_counts().loc[order].cumsum()
    keep = order[: int((size < fraction * len(train)).sum()) + 1]
    return train[train.group.isin(keep)]


def run(df, images, val, fraction: float, seed: int, dev: str) -> dict:
    seed_all(seed)
    start, part = time.time(), subset(df, fraction, seed)
    x, y = load_split(part.assign(use="yes").reindex(df.index), images, "use", "yes", dev)
    y = y.long()
    total = max(MIN_STEPS, EPOCHS * (len(x) // BATCH))
    model = FloodNet(BACKBONE, "softmax").to(dev)
    trainer = Trainer(model, y, LR, total, max(20, total * 2 // EPOCHS), 0.05)
    model.train()
    done = 0
    while done < total:
        for idx in torch.randperm(len(x), device=dev).split(BATCH):
            if len(idx) == BATCH and done < total:
                trainer.step(augment(x[idx].float() / 255, SIZE), y[idx])
                done += 1
    pred, truth = predict(model, val[0], SIZE).argmax(1), val[1].cpu().numpy()
    three = summarize(truth.clip(max=2), pred.clip(max=2))
    return dict(fraction=fraction, seed=seed, images=len(part), sources=int(part.group.nunique()), steps=total,
                macro_f1=summarize(truth, pred)["macro_f1"], mae=summarize(truth, pred)["mae"],
                accuracy=summarize(truth, pred)["accuracy"], accuracy_3_levels=three["accuracy"],
                seconds=round(time.time() - start))


def full_runs(n_train: int) -> list[dict]:
    """100% số ảnh: dùng lại các lần train chính, lấy vòng cuối cho cùng cách chấm."""
    rows = []
    for seed in SEEDS:
        h = json.loads((REPORTS / "runs" / f"{BACKBONE}-softmax-split-s{seed}.json").read_text("utf-8"))["history"][-1]
        rows.append(dict(fraction=1.0, seed=seed, images=n_train, **{k: h[k] for k in ("macro_f1", "mae", "accuracy")}))
    return rows


def plot(rows: list[dict]) -> None:
    g = pd.DataFrame(rows).groupby("fraction")
    x, y = g.images.mean(), g.macro_f1.mean()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.plot(x, y, "-", color="#1b6f8a", lw=2)
    ax.plot([r["images"] for r in rows], [r["macro_f1"] for r in rows], "o", color="#17242b", ms=4)
    for a, b in zip(x, y, strict=True):
        ax.annotate(f"{b:.2f}", (a, b), textcoords="offset points", xytext=(0, 14), ha="center")
    ax.set_xscale("log")
    ax.set(xticks=x, xticklabels=[f"{v:.0f}" for v in x], ylim=(0.3, 0.9), xlabel="Số ảnh dùng để train",
           ylabel="Macro-F1 trên val", title="Thêm nhãn thì mô hình tốt lên bao nhiêu (ô tô)")
    ax.minorticks_off()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "label_curve.png", dpi=140)
    plt.close(fig)


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")
    rows = json.loads(OUT.read_text("utf-8")) if OUT.exists() else []
    rows = [r for r in rows if r["fraction"] < 1]
    known, val = {(r["fraction"], r["seed"]) for r in rows}, None
    for seed in SEEDS:
        for fraction in FRACTIONS:
            if (fraction, seed) in known:
                continue
            val = val or load_split(df, images, "split", "val", dev)
            rows.append(run(df, images, val, fraction, seed, dev))
            print(json.dumps(rows[-1]), flush=True)
            OUT.write_text(json.dumps(rows, indent=1), "utf-8")
            torch.cuda.empty_cache()
    rows += full_runs(int((df.split == "train").sum()))
    OUT.write_text(json.dumps(rows, indent=1), "utf-8")
    plot(rows)
    print(pd.DataFrame(rows).groupby("fraction")[["images", "macro_f1", "accuracy", "mae"]].agg(["mean", "std"])
          .round(3).to_string())


if __name__ == "__main__":
    main()
