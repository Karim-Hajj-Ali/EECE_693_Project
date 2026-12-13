"""Frozen-backbone features for TECHNICAL_NOTES 31.28 (SatMAE vs ImageNet ViT-Large/16).

    python scripts/satmae_frozen.py --backbone satmae --crops <xbd_work\\crops64> \
        --weights <fmow_pretrain.pth> --out <xbd_work\\features\\satmae_post.npz>
    python scripts/satmae_frozen.py --backbone imagenet --crops <xbd_work\\crops64> \
        --out <xbd_work\\features\\imagenet_post.npz>

Each post-disaster crop (X[:, 1] of the crops64 shards) is upsampled to 224 px (bilinear), normalised as
the checkpoint expects, and passed once through the frozen encoder (fp16, no augmentation). One 1024-d
vector per building = mean of the patch tokens after the last block (and the encoder's final norm).
Both backbones use the same architecture (timm vit_large_patch16_224), the same input and the same pooling;
only the pretraining differs. The features are written outside the repo and are never committed.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# SatMAE fMoW-RGB normalisation (SatMAE repo, util/datasets.py, CustomDatasetFromImages)
SATMAE_MEAN = (0.4182007312774658, 0.4214799106121063, 0.3991275727748871)
SATMAE_STD = (0.28774282336235046, 0.27541765570640564, 0.2764017581939697)


def build(backbone: str, weights: str | None):
    import timm
    if backbone == "imagenet":
        m = timm.create_model("vit_large_patch16_224", pretrained=True, num_classes=0)
        cfg = m.pretrained_cfg
        return m, tuple(cfg["mean"]), tuple(cfg["std"]), {"timm_tag": cfg.get("tag"), "hf_hub_id": cfg.get("hf_hub_id")}
    m = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0)
    import argparse as _ap
    torch.serialization.add_safe_globals([_ap.Namespace])   # the checkpoint stores its training args
    ck = torch.load(weights, map_location="cpu", weights_only=True)   # tensors only, no arbitrary unpickling
    sd = ck.get("model", ck)
    enc = {k: v for k, v in sd.items() if not (k.startswith("decoder") or k == "mask_token")}
    dropped = sorted(set(sd) - set(enc))
    res = m.load_state_dict(enc, strict=False)
    missing, unexpected = list(res.missing_keys), list(res.unexpected_keys)
    print(f"SatMAE load: {len(enc)} encoder tensors; dropped {len(dropped)} decoder/mask_token keys; "
          f"missing {missing}; unexpected {unexpected}")
    # 31.28: only decoder / mask_token may be unexpected (dropped above), only the head may be missing
    bad_missing = [k for k in missing if not k.startswith("head")]
    if bad_missing or unexpected:
        raise SystemExit(f"key mismatch beyond decoder/mask_token: missing {bad_missing}, unexpected {unexpected}")
    return m, SATMAE_MEAN, SATMAE_STD, {"dropped": len(dropped), "missing": missing, "unexpected": unexpected,
                                         "checkpoint_epoch": ck.get("epoch") if isinstance(ck, dict) else None}


@torch.no_grad()
def features(model, X_post: np.ndarray, mean, std, device, batch: int = 128) -> np.ndarray:
    """X_post: (n, H, W, 3) uint8 -> (n, 1024) float32 (mean of patch tokens)."""
    m = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(X_post), batch):
        x = torch.from_numpy(X_post[i:i + batch]).to(device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = ((x - m) / s).to(torch.float16 if device.type == "cuda" else torch.float32)
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            tok = model.forward_features(x)            # (b, 1 + 196, 1024), after the final norm
        npt = getattr(model, "num_prefix_tokens", 1)
        out.append(tok[:, npt:].float().mean(1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["satmae", "imagenet"], required=True)
    ap.add_argument("--crops", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args(argv)
    if a.backbone == "satmae" and not a.weights:
        raise SystemExit("--weights is needed for satmae")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, mean, std, info = build(a.backbone, a.weights)
    model = model.eval().to(dev)
    if dev.type == "cuda":
        model = model.half()
    print("backbone", a.backbone, "mean", mean, "std", std, info)
    feats, uid, y, tile, dis = [], [], [], [], []
    for f in sorted(Path(a.crops).glob("*.npz")):
        t0 = time.time()
        z = np.load(f)
        X = z["X"][:, 1]                                   # post image (index 0 = pre)
        feats.append(features(model, X, mean, std, dev, a.batch))
        uid.append(z["uid"].astype(str)); y.append(z["y"]); tile.append(z["tile_id"].astype(str))
        dis.append(np.full(len(X), f.stem))
        print(f"{f.stem}: {len(X)} buildings, {time.time() - t0:.0f} s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, feat=np.concatenate(feats), uid=np.concatenate(uid), y=np.concatenate(y),
             tile_id=np.concatenate(tile), disaster=np.concatenate(dis),
             mean=np.array(mean), std=np.array(std), backbone=a.backbone)
    print("wrote", a.out)


if __name__ == "__main__":
    sys.exit(main())
