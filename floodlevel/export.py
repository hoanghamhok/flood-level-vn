"""Bước 4: PyTorch -> ONNX -> INT8, kiểm tra sai khác và đo tốc độ trên CPU."""
import argparse
import json
import time

import numpy as np
import onnx
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from .augment import resize
from .metrics import summarize
from .models import load_checkpoint
from .paths import INTERIM, MODELS, REPORTS
from .pipeline import session


class Probabilities(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image):
        return self.net(image).softmax(1)


class Reader(CalibrationDataReader):
    def __init__(self, x):
        self.it = iter(x)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x[None]}


def run(sess, x):
    return np.concatenate([sess.run(None, {"image": i[None]})[0] for i in x])


def latency(sess, x, n=60) -> dict:
    for i in range(8):
        sess.run(None, {"image": x[i][None]})
    t = []
    for i in range(n):
        s = time.perf_counter()
        sess.run(None, {"image": x[i % len(x)][None]})
        t.append((time.perf_counter() - s) * 1000)
    return dict(p50_ms=round(float(np.percentile(t, 50)), 1), p95_ms=round(float(np.percentile(t, 95)), 1))


def main(name: str) -> None:
    ev = json.loads((REPORTS / "evaluation.json").read_text("utf-8"))
    assert ev["model"] == name, "Chạy evaluate cho mô hình này trước"
    model, ckpt = load_checkpoint(MODELS / f"{name}.pt")
    size = ckpt["config"]["size"]
    df = pd.read_csv(INTERIM / "manifest.csv")
    images = np.load(INTERIM / "images_256.npy", mmap_mode="r")

    def load(split, limit=None):
        idx = np.flatnonzero(df.split == split)
        if limit:
            idx = np.random.default_rng(0).choice(idx, limit, replace=False)
        x = torch.from_numpy(np.ascontiguousarray(images[np.sort(idx)])).permute(0, 3, 1, 2).float() / 255
        return resize(x, size).numpy(), df.level.values[np.sort(idx)]

    fp32, int8, prep = MODELS / "flood_fp32.onnx", MODELS / "flood_int8.onnx", MODELS / "prep.onnx"
    torch.onnx.export(Probabilities(model).eval(), (torch.zeros(1, 3, size, size),), str(fp32),
                      input_names=["image"], output_names=["probs"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(fp32))
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    quantize_static(str(prep), str(int8), Reader(load("train", 128)[0]), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    prep.unlink()

    x, y = load("val")
    with torch.inference_mode():
        ref = torch.cat([model(torch.from_numpy(x[i : i + 32])).softmax(1) for i in range(0, len(x), 32)]).numpy()
    result = dict(torch_val=summarize(y, ref.argmax(1)))
    for key, path in (("fp32", fp32), ("int8", int8)):
        s = session(path)
        p = run(s, x)
        result[key] = dict(size_mb=round(path.stat().st_size / 1e6, 1), max_abs_diff=float(np.abs(p - ref).max()),
                           agreement=float((p.argmax(1) == ref.argmax(1)).mean()),
                           val_macro_f1=summarize(y, p.argmax(1))["macro_f1"], **latency(s, x))
    # Chỉ dùng INT8 nếu nhanh hơn VÀ mất không quá 1 điểm phần trăm macro-F1 trên val.
    ok = (result["int8"]["val_macro_f1"] >= result["fp32"]["val_macro_f1"] - 0.01
          and result["int8"]["p50_ms"] < result["fp32"]["p50_ms"])
    chosen = int8 if ok else fp32
    result["chosen"] = chosen.name
    deploy = dict(version=name, classifier=chosen.name, detector="yolox_s.onnx", size=size,
                  **{k: ev[k] for k in ("temperature", "min_confidence", "under_cost")})
    (MODELS / "deploy.json").write_text(json.dumps(deploy, indent=2), "utf-8")
    (REPORTS / "export.json").write_text(json.dumps(result, indent=2), "utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    main(p.parse_args().name)
