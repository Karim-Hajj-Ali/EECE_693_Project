"""Damage classifiers built on an ImageNet CNN backbone (ResNet-18 by default).

post_only : post-disaster crop only             (answers "is the pre-disaster image useful?")
early     : pre and post stacked as 6 channels  (early fusion)
siamese   : shared encoder on pre and post, head sees [f_pre, f_post, |f_post - f_pre|] (late fusion)

Backbones (for the accuracy vs compute comparison): resnet18 (default, used for every main result),
resnet34, resnet50, mobilenet_v3_large, efficientnet_b0. All are the torchvision ImageNet versions,
with the classifier removed so the backbone returns its pooled feature vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MODEL_NAMES = ("post_only", "early", "siamese")
BACKBONES = ("resnet18", "resnet34", "resnet50", "mobilenet_v3_large", "efficientnet_b0")

_TV = {
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "resnet34": ("resnet34", "ResNet34_Weights"),
    "resnet50": ("resnet50", "ResNet50_Weights"),
    "mobilenet_v3_large": ("mobilenet_v3_large", "MobileNet_V3_Large_Weights"),
    "efficientnet_b0": ("efficientnet_b0", "EfficientNet_B0_Weights"),
}


def _widen_first_conv(old: nn.Conv2d, in_ch: int) -> nn.Conv2d:
    """Copy the pretrained 3-channel filters to every group of 3 input channels, divided so the first
    layer's initial response matches the 3-channel network."""
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
    with torch.no_grad():
        new.weight.copy_(old.weight.repeat(1, in_ch // 3, 1, 1) / (in_ch // 3))
        if old.bias is not None:
            new.bias.copy_(old.bias)
    return new


def _backbone(name: str, pretrained: bool, in_ch: int = 3) -> tuple[nn.Module, int]:
    if name not in _TV:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    fn, wname = _TV[name]
    weights = getattr(torchvision.models, wname).IMAGENET1K_V1 if pretrained else None
    net = getattr(torchvision.models, fn)(weights=weights)
    if name.startswith("resnet"):
        if in_ch != 3:
            net.conv1 = _widen_first_conv(net.conv1, in_ch)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:  # mobilenet / efficientnet: features -> avgpool -> classifier
        if in_ch != 3:
            net.features[0][0] = _widen_first_conv(net.features[0][0], in_ch)
        dim = next(m for m in net.classifier.modules() if isinstance(m, nn.Linear)).in_features
        net.classifier = nn.Identity()
    return net, dim


def _resnet18(pretrained: bool, in_ch: int = 3) -> tuple[nn.Module, int]:
    """Kept for older scripts: the default backbone."""
    return _backbone("resnet18", pretrained, in_ch)


class _Base(nn.Module):
    def __init__(self, upsample: int | None):
        super().__init__()
        self.upsample = upsample

    def _up(self, x: torch.Tensor) -> torch.Tensor:
        if self.upsample and x.shape[-1] != self.upsample:
            x = F.interpolate(x, size=(self.upsample, self.upsample), mode="bilinear", align_corners=False)
        return x


class PostOnly(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18"):
        super().__init__(upsample)
        self.enc, dim = _backbone(backbone, pretrained)
        self.emb_dim = dim
        self.head = nn.Linear(dim, num_classes)

    def forward(self, pre, post):
        return self.head(self.enc(self._up(post)))


class EarlyFusion(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18"):
        super().__init__(upsample)
        self.enc, dim = _backbone(backbone, pretrained, in_ch=6)
        self.emb_dim = dim
        self.head = nn.Linear(dim, num_classes)

    def forward(self, pre, post):
        return self.head(self.enc(self._up(torch.cat([pre, post], dim=1))))


class Siamese(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18"):
        super().__init__(upsample)
        self.enc, dim = _backbone(backbone, pretrained)
        self.emb_dim = 3 * dim
        self.head = nn.Sequential(nn.Linear(3 * dim, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                  nn.Linear(256, num_classes))

    def forward(self, pre, post):
        n = pre.shape[0]
        f = self.enc(self._up(torch.cat([pre, post], dim=0)))  # one pass, shared weights
        f_pre, f_post = f[:n], f[n:]
        return self.head(torch.cat([f_pre, f_post, (f_post - f_pre).abs()], dim=1))


def build_model(name: str, pretrained: bool = True, num_classes: int = 4,
                upsample: int | None = None, backbone: str = "resnet18") -> nn.Module:
    cls = {"post_only": PostOnly, "early": EarlyFusion, "siamese": Siamese}.get(name)
    if cls is None:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return cls(pretrained, num_classes, upsample, backbone)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_flops(model: nn.Module, side: int = 64) -> float:
    """Forward FLOPs for ONE building (pre + post crop of side x side), counted by torch's FLOP counter.

    Multiply-adds count as 2 FLOPs (the torch convention). Returns GFLOPs.
    """
    from torch.utils.flop_counter import FlopCounterMode

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    x = torch.zeros(1, 3, side, side, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x, x)
    model.train(was_training)
    return fc.get_total_flops() / 1e9
