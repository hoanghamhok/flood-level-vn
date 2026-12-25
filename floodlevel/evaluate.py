"""Bước 3: chọn mô hình theo val, rồi mới chấm trên test.

Tạo reports/evaluation.json và các hình trong reports/figures.
"""
import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, f1_score

from .metrics import group_bootstrap, summarize
from .models import load_checkpoint
from .paths import FIGURES, INTERIM, MODELS, REPORTS
from .pipeline import apply_temperature, expected_cost_level
from .train import load_split, predict

UNDER_COST = 2.0  # báo thấp 1 mức tệ gấp đôi báo cao 1 mức
TARGET_ACCURACY = 0.90  # độ chính xác mong muốn trên các ảnh app dám trả lời
LEVELS = ["0", "1", "2", "3", "4"]


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=range(5), zero_division=0)


def fit_temperature(prob, y) -> float:
    def nll(t):
        return -np.log(apply_temperature(prob, t)[np.arange(len(y)), y] + 1e-12).mean()
    return float(minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x)


def pick_confidence(prob, y, target: float) -> float:
    """Ngưỡng nhỏ nhất (trên val) để các ảnh được trả lời đạt độ chính xác mục tiêu."""
    conf, ok = prob.max(1), prob.argmax(1) == y
    for t in np.arange(0.30, 0.96, 0.01):
        if (conf >= t).sum() >= 30 and ok[conf >= t].mean() >= target:
            return round(float(t), 2)
    return 0.95


def corruptions(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """x: uint8 NCHW. Mô phỏng ảnh điện thoại trong điều kiện xấu."""
    rng = np.random.default_rng(0)
    imgs = x.permute(0, 2, 3, 1).cpu().numpy()

    def run(f):
        return torch.from_numpy(np.stack([f(i) for i in imgs])).permute(0, 3, 1, 2).contiguous().to(x.device)

    def rain(i):
        layer = np.zeros(i.shape[:2], np.uint8)
        for px, py in rng.integers(0, i.shape[0], (150, 2)):
            cv2.line(layer, (int(px), int(py)), (int(px) + 3, int(py) + 16), 200, 1)
        return np.clip(i * 0.85 + cv2.GaussianBlur(layer, (3, 3), 0)[..., None] * 0.6, 0, 255).astype(np.uint8)

    return {
        "Tối (ban đêm)": run(lambda i: ((i / 255.0) ** 2.0 * 140).astype(np.uint8)),
        "Mờ (rung tay)": run(lambda i: cv2.blur(i, (9, 3))),
        "Mưa": run(rain),
        "Nén JPEG mạnh": run(lambda i: cv2.imdecode(cv2.imencode(".jpg", i, [cv2.IMWRITE_JPEG_QUALITY, 12])[1], 1)),
        "Độ phân giải thấp": run(
            lambda i: cv2.resize(cv2.resize(i, (64, 64), interpolation=cv2.INTER_AREA), i.shape[:2])),
    }


def grad_cam(model, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    store = {}
    h = model.features[-1].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    with torch.enable_grad():
        out = model(x.requires_grad_(True))
        pred = out.argmax(1)
        grad = torch.autograd.grad(out.gather(1, pred[:, None]).sum(), store["a"])[0]
    h.remove()
    cam = (grad.mean((2, 3), keepdim=True) * store["a"]).sum(1).relu().detach()
    cam = cam / cam.amax((1, 2), keepdim=True).clamp_min(1e-6)
    return cam.cpu().numpy(), pred.cpu().numpy()


def gallery(model, x, y, idx, size, path, title):
    cams, preds = grad_cam(model, torch.nn.functional.interpolate(x[idx].float() / 255, (size, size), mode="area"))
    fig, ax = plt.subplots(2, len(idx), figsize=(1.75 * len(idx), 4), squeeze=False)
    for c, i in enumerate(idx):
        img = x[i].permute(1, 2, 0).cpu().numpy()
        heat = cv2.applyColorMap((cv2.resize(cams[c], img.shape[:2]) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        ax[0, c].imshow(img)
        ax[0, c].set_title(f"thật {int(y[i])} · đoán {preds[c]}", fontsize=9)
        ax[1, c].imshow(cv2.addWeighted(img, 0.5, heat[..., ::-1], 0.5, 0))
        ax[0, c].axis("off")
        ax[1, c].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(y, pred, path):
    cm = confusion_matrix(y, pred, labels=range(5))
    rate = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if rate[i, j] > 0.55 else "#222")
    ax.set(xticks=range(5), yticks=range(5), xlabel="Mức mô hình đoán", ylabel="Mức thật",
           title="Tập test: đoán đúng nằm trên đường chéo")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")
    model, ckpt = load_checkpoint(MODELS / f"{name}.pt", dev)
    size = ckpt["config"]["size"]
    xva, yva = load_split(df, images, "split", "val", dev)
    xte, yte = load_split(df, images, "split", "test", dev)
    yva, yte = yva.cpu().numpy(), yte.cpu().numpy()
    groups = df.group[df.split == "test"].values

    raw_va, raw_te = predict(model, xva, size), predict(model, xte, size)
    t = fit_temperature(raw_va, yva)
    pva, pte = apply_temperature(raw_va, t), apply_temperature(raw_te, t)
    conf_min = pick_confidence(pva, yva, TARGET_ACCURACY)
    argmax, careful = pte.argmax(1), expected_cost_level(pte, UNDER_COST)
    keep = pte.max(1) >= conf_min

    report = dict(
        model=name, temperature=t, min_confidence=conf_min, under_cost=UNDER_COST,
        val=summarize(yva, pva.argmax(1), pva),
        test_uncalibrated_ece=summarize(yte, raw_te.argmax(1), raw_te)["ece"],
        test_argmax=summarize(yte, argmax, pte),
        test_argmax_macro_f1_ci95=group_bootstrap(yte, argmax, groups, macro_f1),
        test_careful=summarize(yte, careful),
        test_answered=dict(coverage=float(keep.mean()), argmax=summarize(yte[keep], argmax[keep]),
                           careful=summarize(yte[keep], careful[keep])),
        per_class_f1=f1_score(yte, argmax, average=None, labels=range(5)).round(4).tolist(),
        robustness={k: summarize(yte, predict(model, v, size).argmax(1))["macro_f1"]
                    for k, v in corruptions(xte).items()},
    )
    (REPORTS / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    plot_confusion(yte, argmax, FIGURES / "confusion_matrix.png")

    conf = pte.max(1)
    gap = np.abs(argmax - yte)
    wrong = np.lexsort((-conf, -gap))[:8]
    right = [int(np.flatnonzero((yte == k) & (argmax == k))[j]) for k in range(5) for j in (0, 5)]
    gallery(model, xte, yte, wrong.tolist(), size, FIGURES / "errors.png", "Các lỗi nặng nhất trên tập test")
    gallery(model, xte, yte, right, size, FIGURES / "correct.png", "Các ảnh đoán đúng: vùng sáng là nơi mô hình chú ý")
    te = df[df.split == "test"].reset_index(drop=True)
    te = te.assign(pred=argmax, careful=careful, confidence=conf.round(3))
    te.to_csv(REPORTS / "test_predictions.csv", index=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    main(p.parse_args().name)
