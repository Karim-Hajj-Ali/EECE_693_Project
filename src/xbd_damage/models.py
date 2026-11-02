"""Damage classifiers built on a ResNet-18 backbone.

post_only : post-disaster crop only             (answers "is the pre-disaster image useful?")
early     : pre and post stacked as 6 channels  (early fusion)
siamese   : shared encoder on pre and post, head sees [f_pre, f_post, |f_post - f_pre|] (late fusion)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MODEL_NAMES = ("post_only", "early", "siamese")


def _resnet18(pretrained: bool, in_ch: int = 3) -> tuple[nn.Module, int]:
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    if in_ch != 3:
        old = net.conv1
        new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
        with torch.no_grad():  # replicate pretrained filters across the extra channels
            new.weight.copy_(old.weight.repeat(1, in_ch // 3, 1, 1) / (in_ch // 3))
        net.conv1 = new
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, dim


class _Base(nn.Module):
    def __init__(self, upsample: int | None):
        super().__init__()
        self.upsample = upsample

    def _up(self, x: torch.Tensor) -> torch.Tensor:
        if self.upsample and x.shape[-1] != self.upsample:
            x = F.interpolate(x, size=(self.upsample, self.upsample), mode="bilinear", align_corners=False)
        return x


class PostOnly(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None):
        super().__init__(upsample)
        self.enc, dim = _resnet18(pretrained)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, pre, post):
        return self.head(self.enc(self._up(post)))


class EarlyFusion(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None):
        super().__init__(upsample)
        self.enc, dim = _resnet18(pretrained, in_ch=6)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, pre, post):
        return self.head(self.enc(self._up(torch.cat([pre, post], dim=1))))


class Siamese(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None):
        super().__init__(upsample)
        self.enc, dim = _resnet18(pretrained)
        self.head = nn.Sequential(nn.Linear(3 * dim, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                  nn.Linear(256, num_classes))

    def forward(self, pre, post):
        n = pre.shape[0]
        f = self.enc(self._up(torch.cat([pre, post], dim=0)))  # one pass, shared weights
        f_pre, f_post = f[:n], f[n:]
        return self.head(torch.cat([f_pre, f_post, (f_post - f_pre).abs()], dim=1))


def build_model(name: str, pretrained: bool = True, num_classes: int = 4,
                upsample: int | None = None) -> nn.Module:
    cls = {"post_only": PostOnly, "early": EarlyFusion, "siamese": Siamese}.get(name)
    if cls is None:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return cls(pretrained, num_classes, upsample)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
