"""Damage classifiers built on an ImageNet CNN backbone (ResNet-18 by default).

post_only : post-disaster crop only             (answers "is the pre-disaster image useful?")
early     : pre and post stacked as 6 channels  (early fusion)
siamese   : shared encoder on pre and post, head sees [f_pre, f_post, |f_post - f_pre|] (late fusion)

views     : (1.0,) by default. (1.0, 0.8) adds a second, tighter view of the same crop: the centre 80% of
            each crop (for crops cut at 1.5x the building, that is a 1.2x window at full resolution).
            Both views go through the SAME encoder; their pooled features are concatenated for the
            head (TECHNICAL_NOTES 31.16). post_only and early only.

mask=True : every image gets a 4th input channel with the footprint of the building being judged
            (crops.py --mask), so post_only / siamese read 4 channels and early reads 8. The new
            channel's first-layer weights start at ZERO, so at step 0 the network computes exactly
            what the ImageNet model computes and only learns to use the mask during training.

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


def _first_conv(old: nn.Conv2d, groups: int, mask: bool) -> nn.Conv2d:
    """First conv for ``groups`` stacked images of 3 (+1 mask) channels each: [r,g,b,(m)] * groups.

    The RGB filters are the old ones divided by ``groups`` (as in _widen_first_conv); mask filters are 0.
    """
    per = 3 + int(mask)
    new = nn.Conv2d(groups * per, old.out_channels, old.kernel_size, old.stride, old.padding,
                    bias=old.bias is not None)
    with torch.no_grad():
        w = torch.zeros_like(new.weight)
        for g in range(groups):
            w[:, g * per:g * per + 3] = old.weight / groups
        new.weight.copy_(w)
        if old.bias is not None:
            new.bias.copy_(old.bias)
    return new


def _backbone(name: str, pretrained: bool, in_ch: int = 3, mask: bool = False) -> tuple[nn.Module, int]:
    """in_ch = 3 x number of stacked images (3 or 6); mask adds one footprint channel per image."""
    if name not in _TV:
        raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")
    fn, wname = _TV[name]
    weights = getattr(torchvision.models, wname).IMAGENET1K_V1 if pretrained else None
    net = getattr(torchvision.models, fn)(weights=weights)
    groups = in_ch // 3
    if name.startswith("resnet"):
        if in_ch != 3 or mask:
            net.conv1 = _first_conv(net.conv1, groups, mask)
        dim = net.fc.in_features
        net.fc = nn.Identity()
    else:  # mobilenet / efficientnet: features -> avgpool -> classifier
        if in_ch != 3 or mask:
            net.features[0][0] = _first_conv(net.features[0][0], groups, mask)
        dim = next(m for m in net.classifier.modules() if isinstance(m, nn.Linear)).in_features
        net.classifier = nn.Identity()
    return net, dim


def _resnet18(pretrained: bool, in_ch: int = 3) -> tuple[nn.Module, int]:
    """Kept for older scripts: the default backbone."""
    return _backbone("resnet18", pretrained, in_ch)


def center_view(x: torch.Tensor, frac: float) -> torch.Tensor:
    """Centre crop keeping ``frac`` of the side (frac=1 returns x)."""
    if frac >= 1.0:
        return x
    side = x.shape[-1]
    s = max(1, int(round(side * frac)))
    o = (side - s) // 2
    return x[..., o:o + s, o:o + s]


class _Base(nn.Module):
    def __init__(self, upsample: int | None, mask: bool = False, views: tuple = (1.0,)):
        super().__init__()
        self.upsample = upsample
        self.mask = mask
        self.in_ch_per_image = 3 + int(mask)
        self.views = tuple(float(v) for v in views)

    def _encode_views(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder features of every view, concatenated: (N, dim * len(views)). One encoder pass."""
        if self.views == (1.0,):
            return self.enc(self._up(x))
        if not self.upsample:
            raise ValueError("several views need --upsample (all views are resized to the same side)")
        n = x.shape[0]
        f = self.enc(torch.cat([self._up(center_view(x, v)) for v in self.views], dim=0))
        return torch.cat(list(f.split(n, dim=0)), dim=1)

    def _up(self, x: torch.Tensor) -> torch.Tensor:
        if self.upsample and x.shape[-1] != self.upsample:
            x = F.interpolate(x, size=(self.upsample, self.upsample), mode="bilinear", align_corners=False)
        return x


class PostOnly(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18",
                 mask: bool = False, views: tuple = (1.0,)):
        super().__init__(upsample, mask, views)
        self.enc, dim = _backbone(backbone, pretrained, mask=mask)
        self.emb_dim = dim * len(self.views)
        self.head = nn.Linear(self.emb_dim, num_classes)

    def forward(self, pre, post):
        return self.head(self._encode_views(post))


class EarlyFusion(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18",
                 mask: bool = False, views: tuple = (1.0,)):
        super().__init__(upsample, mask, views)
        self.enc, dim = _backbone(backbone, pretrained, in_ch=6, mask=mask)
        self.emb_dim = dim * len(self.views)
        self.head = nn.Linear(self.emb_dim, num_classes)

    def forward(self, pre, post):
        return self.head(self._encode_views(torch.cat([pre, post], dim=1)))


class Siamese(_Base):
    def __init__(self, pretrained: bool, num_classes: int, upsample: int | None, backbone: str = "resnet18",
                 mask: bool = False):
        super().__init__(upsample, mask)
        self.enc, dim = _backbone(backbone, pretrained, mask=mask)
        self.emb_dim = 3 * dim
        self.head = nn.Sequential(nn.Linear(3 * dim, 256), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                  nn.Linear(256, num_classes))

    def forward(self, pre, post):
        n = pre.shape[0]
        f = self.enc(self._up(torch.cat([pre, post], dim=0)))  # one pass, shared weights
        f_pre, f_post = f[:n], f[n:]
        return self.head(torch.cat([f_pre, f_post, (f_post - f_pre).abs()], dim=1))


def ordinal_probs(logits: torch.Tensor) -> torch.Tensor:
    """Class probabilities from K-1 ordinal logits, logit_k = log-odds of P(damage > k).

    The cumulative probabilities are made non-increasing (running minimum) so the class
    probabilities P(y=0)=1-s_0, P(y=k)=s_(k-1)-s_k, P(y=K-1)=s_(K-2) are all >= 0 and sum to 1.
    """
    s = torch.sigmoid(logits.float())
    s = torch.cummin(s, dim=1).values
    one = torch.ones_like(s[:, :1])
    zero = torch.zeros_like(s[:, :1])
    upper = torch.cat([one, s], dim=1)
    lower = torch.cat([s, zero], dim=1)
    return (upper - lower).clamp_min(0)


def to_probs(model: nn.Module, logits: torch.Tensor) -> torch.Tensor:
    """Softmax for the usual 4-logit head, ordinal_probs for a model trained with --ordinal."""
    if getattr(model, "ordinal", False):
        return ordinal_probs(logits)
    return torch.softmax(logits.float(), dim=1)


def build_model(name: str, pretrained: bool = True, num_classes: int = 4,
                upsample: int | None = None, backbone: str = "resnet18", mask: bool = False,
                views: tuple = (1.0,)) -> nn.Module:
    cls = {"post_only": PostOnly, "early": EarlyFusion, "siamese": Siamese}.get(name)
    if cls is None:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    if tuple(views) != (1.0,):
        if cls is Siamese:
            raise ValueError("several views are implemented for post_only and early only")
        return cls(pretrained, num_classes, upsample, backbone, mask, views=tuple(views))
    return cls(pretrained, num_classes, upsample, backbone, mask)


def require_no_mask(train_args: dict, tool: str) -> None:
    """Analysis tools that build their own image tensors do not add the footprint channel yet."""
    if train_args.get("mask"):
        raise SystemExit(f"{tool} does not support runs trained with --mask yet "
                         f"(it feeds 3-channel images); use evaluate / aggregate / footprint_analysis instead")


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
    x = torch.zeros(1, getattr(model, "in_ch_per_image", 3), side, side, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x, x)
    model.train(was_training)
    return fc.get_total_flops() / 1e9
