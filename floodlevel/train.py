"""Bước 2: fine-tune. Chọn epoch theo tập val, không nhìn tập test.

python -m floodlevel.train --backbone efficientnet_b0 --head ordinal
"""
import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .augment import augment, resize
from .metrics import summarize
from .models import FloodNet
from .paths import INTERIM, MODELS, REPORTS


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def predict(model, images, size: int, batch: int = 32) -> np.ndarray:
    """Batch cuối được đệm cho đủ: mỗi kích thước batch mới làm GPU khởi động lại hơn 10 giây."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = resize(images[i : i + batch].float() / 255, size)
        n = len(x)
        if n < batch:
            x = torch.cat([x, x.new_zeros(batch - n, *x.shape[1:])])
        with torch.autocast("cuda", enabled=x.is_cuda):
            logits = model(x)
        out.append(logits[:n].float().softmax(1).cpu())
    return torch.cat(out).numpy()


def load_split(df, images, column: str, split: str, device):
    idx = np.flatnonzero(df[column] == split)
    x = torch.from_numpy(np.ascontiguousarray(images[idx])).permute(0, 3, 1, 2).contiguous()
    return x.to(device), torch.tensor(df.level.values[idx], device=device)


class Trainer:
    """Tối ưu hóa dùng chung cho mọi thí nghiệm: AdamW, warmup rồi giảm theo cosine, AMP, cắt gradient."""

    def __init__(self, model, ytr, lr: float, total: int, warm: int, smoothing: float, classes: int = 5,
                 amp: bool = True):
        head = list(model.net.classifier.parameters())
        head_ids = {id(p) for p in head}
        body = [p for p in model.parameters() if id(p) not in head_ids]
        self.model, self.smoothing, self.cuda = model, smoothing, ytr.is_cuda and amp
        self.opt = torch.optim.AdamW([dict(params=body, lr=lr), dict(params=head, lr=lr * 10)], weight_decay=0.05)
        self.sched = torch.optim.lr_scheduler.LambdaLR(
            self.opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total))))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cuda)
        counts = torch.bincount(ytr, minlength=classes).float().clamp(min=1)
        self.weight = (counts.mean() / counts).sqrt()

    def step(self, x, y) -> float:
        with torch.autocast("cuda", enabled=self.cuda):
            logits = self.model(x)
        loss = F.cross_entropy(logits.float(), y, weight=self.weight, label_smoothing=self.smoothing)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        return loss.item()


def fit(cfg: argparse.Namespace) -> dict:
    seed_all(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")
    xtr, ytr = load_split(df, images, cfg.split_column, "train", dev)
    xva, yva = load_split(df, images, cfg.split_column, "val", dev)

    model = FloodNet(cfg.backbone, cfg.head).to(dev)
    steps = len(xtr) // cfg.batch
    trainer = Trainer(model, ytr, cfg.lr, cfg.epochs * steps, 2 * steps, 0.05 if cfg.head == "softmax" else 0.0)

    history, best, best_state, start = [], None, None, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        loss_sum = 0.0
        for idx in torch.randperm(len(xtr), device=dev)[: steps * cfg.batch].split(cfg.batch):
            loss_sum += trainer.step(augment(xtr[idx].float() / 255, cfg.size), ytr[idx]) * len(idx)
        prob = predict(model, xva, cfg.size)
        row = dict(epoch=epoch, train_loss=loss_sum / (steps * cfg.batch), **summarize(yva.cpu(), prob.argmax(1), prob))
        history.append(row)
        print(f"{cfg.name} e{epoch:02d} loss={row['train_loss']:.3f} "
              f"val_f1={row['macro_f1']:.3f} mae={row['mae']:.3f}", flush=True)
        if best is None or row["macro_f1"] > best["macro_f1"]:
            best = row
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    MODELS.mkdir(exist_ok=True)
    config = vars(cfg)
    torch.save(dict(state=best_state, config=config, val=best), MODELS / f"{cfg.name}.pt")
    result = dict(name=cfg.name, config=config, best_val=best, seconds=round(time.time() - start, 1),
                  params_m=round(sum(p.numel() for p in model.parameters()) / 1e6, 2), history=history)
    runs = REPORTS / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"{cfg.name}.json").write_text(json.dumps(result, indent=1), "utf-8")
    log_mlflow(result)
    return result


def log_mlflow(result: dict) -> None:
    """Ghi vào MLflow nếu có cài; file JSON trong reports/runs vẫn là nguồn chính."""
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(f"sqlite:///{(REPORTS.parent / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("flood-level")
    with mlflow.start_run(run_name=result["name"]):
        mlflow.log_params(result["config"])
        for row in result["history"]:
            mlflow.log_metrics({k: v for k, v in row.items() if k not in ("epoch", "n")}, step=row["epoch"])
        mlflow.log_metric("best_val_macro_f1", result["best_val"]["macro_f1"])


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="efficientnet_b0")
    p.add_argument("--head", choices=["softmax", "ordinal"], default="softmax")
    p.add_argument("--split-column", default="split", choices=["split", "official_split"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name")
    a = p.parse_args(argv)
    a.name = a.name or f"{a.backbone}-{a.head}-{a.split_column}-s{a.seed}"
    return a


if __name__ == "__main__":
    fit(parse_args())
