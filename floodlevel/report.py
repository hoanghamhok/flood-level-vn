"""Bước 6: gộp kết quả các lần chạy thành bảng và biểu đồ cho báo cáo."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .metrics import summarize
from .models import load_checkpoint
from .paths import FIGURES, INTERIM, MODELS, REPORTS
from .train import load_split, predict

LABEL = {"efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny", "mobilenet_v3_large": "MobileNetV3-L"}


def runs_table() -> pd.DataFrame:
    rows = []
    for f in sorted((REPORTS / "runs").glob("*.json")):
        r = json.loads(f.read_text("utf-8"))
        c, v = r["config"], r["best_val"]
        rows.append(dict(name=r["name"], backbone=c["backbone"], head=c["head"], split=c["split_column"],
                         seed=c["seed"], params_m=r["params_m"], seconds=r["seconds"], best_epoch=v["epoch"],
                         **{k: v[k] for k in ("macro_f1", "accuracy", "mae", "qwk", "severe_under_rate")}))
    return pd.DataFrame(rows)


def leakage(table: pd.DataFrame) -> dict | None:
    """Chấm mô hình train trên cách chia của tác giả: phần test bị rò rỉ so với phần sạch."""
    names = table[table.split == "official_split"].name
    if names.empty:
        return None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")
    x, y = load_split(df, images, "official_split", "test", dev)
    y = y.cpu().numpy()
    seen = df[df.official_split == "test"].group.isin(set(df[df.official_split == "train"].group)).values
    parts = {"all": np.ones_like(seen), "leaked": seen, "clean": ~seen}
    out = {k: [] for k in parts}
    for n in names:
        model, _ = load_checkpoint(MODELS / f"{n}.pt", dev)
        pred = predict(model, x, 224).argmax(1)
        for k, m in parts.items():
            out[k].append(summarize(y[m], pred[m]))
    keys = ("accuracy", "macro_f1", "mae")
    return {k: dict(n=int(parts[k].sum()), **{m: float(np.mean([r[m] for r in v])) for m in keys})
            for k, v in out.items()}


def plot_models(table: pd.DataFrame) -> None:
    t = table[table.split == "split"]
    base = json.loads((REPORTS / "baseline.json").read_text("utf-8"))["val"]["macro_f1"]
    groups = [("HOG + SVM", [base])] + [
        (f"{LABEL[b]}\n{'thứ tự' if h == 'ordinal' else 'softmax'}", g.macro_f1.tolist())
        for (b, h), g in t.groupby(["backbone", "head"])]
    groups.sort(key=lambda g: np.mean(g[1]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (_, v) in enumerate(groups):
        ax.barh(i, np.mean(v), color="#1b6f8a" if i else "#9aa7ac", height=0.62)
        ax.plot(v, [i] * len(v), "o", color="#17242b", ms=4)
        ax.text(max(v) + 0.012, i, f"{np.mean(v):.3f}", va="center", fontsize=10)
    ax.set(yticks=range(len(groups)), yticklabels=[g[0] for g in groups], xlim=(0, 1), xlabel="Macro-F1 trên tập val",
           title="So sánh mô hình (chấm đen: từng lần chạy)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_comparison.png", dpi=140)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    table = runs_table()
    table.to_csv(REPORTS / "runs.csv", index=False)
    plot_models(table)
    summary = table.groupby(["split", "backbone", "head"])[["macro_f1", "mae", "severe_under_rate"]]
    print(summary.agg(["mean", "std", "count"]).round(4).to_string())
    leak = leakage(table)
    if leak:
        (REPORTS / "leakage.json").write_text(json.dumps(leak, indent=2), "utf-8")
        print(json.dumps(leak, indent=1))


if __name__ == "__main__":
    main()
