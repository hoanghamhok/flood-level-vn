"""Tăng cường dữ liệu theo từng ảnh, chạy trên GPU.

Không lật dọc và không xoay mạnh: hướng của mặt nước là thông tin chính.
"""
import torch
import torch.nn.functional as F
from torchvision.transforms.v2.functional import gaussian_blur


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x, (size, size), mode="bilinear", antialias=True, align_corners=False)


def augment(x: torch.Tensor, size: int) -> torch.Tensor:
    n, dev = len(x), x.device

    def u(lo, hi, *shape):
        return torch.rand(n, *shape, device=dev) * (hi - lo) + lo

    angle, zoom = u(-0.12, 0.12), u(0.78, 1.05)
    flip = torch.where(u(0, 1) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * zoom, torch.sin(angle) * zoom
    theta = torch.stack([
        torch.stack([cos * flip, -sin, u(-0.1, 0.1)], 1),
        torch.stack([sin * flip, cos, u(-0.1, 0.1)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, (n, 3, size, size), align_corners=False),
                      padding_mode="reflection", align_corners=False)

    x = x * u(0.7, 1.3, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.7, 1.3, 1, 1, 1) + mean
    gray = x.mean(1, keepdim=True)
    x = gray + (x - gray) * u(0.5, 1.4, 1, 1, 1)
    x = x * u(0.93, 1.07, 3, 1, 1)

    night = u(0, 1) < 0.15  # mưa bão thường tối
    x = torch.where(night[:, None, None, None], x.clamp(0, 1) ** 1.8 * 0.6, x)
    if torch.rand(()) < 0.25:
        x = gaussian_blur(x, [5, 5], [float(torch.rand(()) * 1.5 + 0.3)])
    noisy = u(0, 1) < 0.2
    x = x + torch.randn_like(x) * 0.04 * noisy[:, None, None, None]
    return x.clamp(0, 1)
