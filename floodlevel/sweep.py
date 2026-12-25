"""Chạy lần lượt các thí nghiệm; bỏ qua cái đã có kết quả."""
import sys

import torch

from .paths import REPORTS
from .train import fit, parse_args

STAGES = {
    # Cùng mô hình, khác cách chia dữ liệu -> đo mức "ảo" do rò rỉ.
    "leak": [("efficientnet_b0", "softmax", "official_split", s) for s in (0, 1)],
    "compare": [(b, h, "split", 0) for b in ("efficientnet_b0", "convnext_tiny", "mobilenet_v3_large")
                for h in ("softmax", "ordinal")],
    # Lặp lại hai mô hình dẫn đầu để biết chênh lệch có lớn hơn dao động ngẫu nhiên không.
    "seeds": [(b, "softmax", "split", s) for s in (1, 2) for b in ("efficientnet_b0", "convnext_tiny")],
}


def main(stages: list[str]) -> None:
    for stage in stages:
        for backbone, head, split, seed in STAGES[stage]:
            args = parse_args(["--backbone", backbone, "--head", head, "--split-column", split,
                               "--seed", str(seed), "--epochs", "15"])
            if (REPORTS / "runs" / f"{args.name}.json").exists():
                continue
            fit(args)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or list(STAGES))
