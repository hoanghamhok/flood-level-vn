"""Backbone đã học trên ImageNet + một trong hai loại đầu ra."""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision import models as tv

from .paths import NUM_CLASSES

BACKBONES = {
    "mobilenet_v3_large": (tv.mobilenet_v3_large, tv.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (tv.efficientnet_b0, tv.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "convnext_tiny": (tv.convnext_tiny, tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class OrdinalHead(nn.Module):
    """Ordered logit: một điểm "độ ngập" và K-1 ngưỡng tăng dần.

    Mô hình biết mức 4 xa mức 0 hơn mức 1, điều mà softmax thường không biết.
    Trả về log-xác suất từng mức, nên dùng chung cross-entropy với đầu softmax.
    """

    def __init__(self, in_features: int, classes: int = NUM_CLASSES):
        super().__init__()
        self.score = nn.Linear(in_features, 1)
        self.first = nn.Parameter(torch.tensor(-2.0))
        self.gaps = nn.Parameter(torch.full((classes - 2,), 1.0))

    def thresholds(self) -> torch.Tensor:
        return torch.cat([self.first[None], self.first + torch.cumsum(F.softplus(self.gaps), 0)])

    def forward(self, x):
        s = self.score(x).float()
        above = torch.sigmoid(s - self.thresholds())  # P(y > k)
        ones, zeros = torch.ones_like(s), torch.zeros_like(s)
        probs = torch.cat([ones, above], 1) - torch.cat([above, zeros], 1)
        return torch.log(probs.clamp_min(1e-6))


class FloodNet(nn.Module):
    def __init__(self, backbone: str, head: str = "softmax", pretrained: bool = True,
                 classes: int = NUM_CLASSES):
        super().__init__()
        build, weights = BACKBONES[backbone]
        self.net = build(weights=weights if pretrained else None)
        last = self.net.classifier[-1]
        self.net.classifier[-1] = (
            OrdinalHead(last.in_features, classes) if head == "ordinal" else nn.Linear(last.in_features, classes)
        )
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):  # x: RGB trong [0, 1]
        return self.net((x - self.mean) / self.std)

    @property
    def features(self):
        return self.net.features


def load_checkpoint(path, device="cpu") -> tuple[FloodNet, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = FloodNet(cfg["backbone"], cfg["head"], pretrained=False, classes=cfg.get("classes", NUM_CLASSES))
    model.load_state_dict(ckpt["state"])
    return model.to(device).eval(), ckpt
