"""Xuất bộ 6 mô hình xe máy đã đạt cả val và test. Không chấm lại hai tập đó."""
import json
import time

import numpy as np
import onnx
import torch
from torch import nn

from . import motorbike as bike
from .augment import resize
from .download import sha256
from .paths import MODELS, REPORTS
from .pipeline import session


class Ensemble(nn.Module):
    """ONNX nhận hai ảnh đã cắt. Mỗi mạng trả xác suất trước khi lấy trung bình."""

    def __init__(self, models):
        super().__init__()
        self.full, self.wheels = (nn.ModuleList(group) for group in models)

    def forward(self, image, wheels):
        probs = [net(image).softmax(1) for net in self.full]
        probs.extend(net(wheels).softmax(1) for net in self.wheels)
        return torch.stack(probs).mean(0)


def check_report(report, path):
    for split in ("val", "test"):
        if report.get(split, {}).get("gate", {}).get("passed") is not True:
            raise ValueError(f"Mô hình xe máy chưa đạt trên {split}.")
    if report.get("checkpoint_sha256") != sha256(path):
        raise ValueError("File mô hình không khớp với báo cáo.")


def main():
    report = json.loads(bike.REPORT.read_text("utf-8"))
    check_report(report, bike.MODEL)
    models = bike.load_models(bike.MODEL, "cpu")
    if [len(group) for group in models] != [3, 3]:
        raise ValueError("Cần 3 mô hình cho mỗi cách cắt.")
    net = Ensemble(models).eval()
    # Đối chiếu việc chuyển định dạng bằng ảnh train, không dùng val hoặc test để chỉnh mô hình.
    df = bike.load_labels(bike.OUT)
    tr = df[df.split == "train"].groupby("level").head(3)
    views = [resize(x.float() / 255, bike.SIZE) for x in bike.load_views(tr, bike.OUT, "cpu")]
    with torch.inference_mode():
        ref = np.mean([model(x).softmax(1).numpy() for group, x in zip(models, views, strict=True)
                       for model in group], axis=0)

    dest = MODELS / "motorbike_fp32.onnx"
    temp = dest.with_suffix(".onnx.part")
    torch.onnx.export(net, tuple(x[:1] for x in views), str(temp), input_names=["image", "wheels"],
                      output_names=["probs"], opset_version=17, dynamo=False)
    onnx.checker.check_model(str(temp))
    sess = session(temp, threads=4)
    probs, times = [], []
    for image, wheels in zip(*views, strict=True):
        start = time.perf_counter()
        probs.append(sess.run(None, {"image": image[None].numpy(), "wheels": wheels[None].numpy()})[0][0])
        times.append((time.perf_counter() - start) * 1000)
    probs = np.stack(probs)
    np.testing.assert_allclose(probs, ref, rtol=0, atol=1e-4)
    np.testing.assert_array_equal(probs.argmax(1), ref.argmax(1))
    config = dict(classifier=dest.name, sha256=sha256(temp), size=bike.SIZE, wheel_top=bike.VIEWS[1],
                  min_confidence=0.8)
    result = dict(checkpoint_sha256=report["checkpoint_sha256"], onnx_sha256=config["sha256"],
                  size_mb=round(temp.stat().st_size / 1e6, 1), train_examples=len(tr),
                  max_abs_diff=float(np.abs(probs - ref).max()),
                  agreement=float((probs.argmax(1) == ref.argmax(1)).mean()),
                  median_cpu_ms=round(float(np.median(times)), 1))
    temp.replace(dest)
    for path, obj in [(MODELS / "motorbike.json", config), (REPORTS / "export_motorbike.json", result)]:
        path.write_text(json.dumps(obj, indent=2) + "\n", "utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
