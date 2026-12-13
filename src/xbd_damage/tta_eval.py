"""Score finished runs on their test set with 4-way flip TTA (Phase 3, TECHNICAL_NOTES 31.3).

For every run folder: rebuild the test set exactly as in training (same shards, mask, context and
its training-only scaling), load best.pt (the SWA model) and save
    <run>/test_probs_tta.npz : probs_plain, probs_tta (mean softmax over identity / hflip / vflip /
                               both, applied identically to the pre crop, the post crop and the mask),
                               y, tile_id, uid, disaster, area
With --mask-zero (mask runs only) it also saves probs with the mask channel set to zero (the
blanking check). Metrics, ensembles and bootstraps are computed from these files by
xbd_damage.final_report (numpy only), so the GPU part runs once.

    python -m xbd_damage.tta_eval --runs "..\\xbd_work\\runs\\p3_*" [--mask-zero]
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .models import build_model, to_probs

FLIPS = ((), (-1,), (-2,), (-1, -2))


def load(run: Path, device):
    res = json.loads((run / "results.json").read_text())
    a = res["args"]
    ctx = None
    if a.get("context"):
        ctx = {"path": a["context"], "features": a["context_features"], "dropout": 0.0,
               "mask_disasters": a.get("context_mask"), "noperim": a.get("context_noperim", False)}
    ds = make_datasets(a["shards"], a["test_disasters"], a["val_frac"], a["seed"],
                       exclude_train=a.get("exclude_train"), random_split=a.get("random_split"),
                       train_frac=a.get("train_frac", 1.0), context=ctx, val_disasters=a.get("val_disasters"),
                       use_mask=a.get("mask", False), diag_tile_val=a.get("diag_tile_val", False))
    if ctx:
        from .fusion import ContextFusion

        model = ContextFusion(a["model"], ds["train"].ctx.shape[1], False, 3 if a.get("ordinal") else 4, a.get("upsample"),
                              backbone=a.get("backbone", "resnet18"), mask=a.get("mask", False))
        if res.get("context_stats"):  # same scaling as in training (computed from training buildings)
            assert np.allclose(ds["context_stats"]["mean"], res["context_stats"]["mean"])
    else:
        tv = a.get("two_view")
        model = build_model(a["model"], False, 3 if a.get("ordinal") else 4, a.get("upsample"),
                            a.get("backbone", "resnet18"), mask=a.get("mask", False),
                            views=(1.0, tv) if tv else (1.0,))
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.ordinal = bool(a.get("ordinal"))
    return model.to(device).eval(), ds["test"], a, res


@torch.no_grad()
def predict(model, test, device, mask_zero: bool = False, use_mask: bool = False, clahe: bool = False):
    if hasattr(test, "ctx"):
        plain = copy.copy(test)
        plain.augment = False
        loader = DataLoader(plain, batch_size=256, shuffle=False, num_workers=0)
    else:
        from .batches import FastBatches

        loader = FastBatches(test, 256, False, device, augment=False, clahe=clahe)
    p_plain, p_tta = [], []
    for *xs, _ in loader:
        xs = [x.to(device) for x in xs]
        pre, post, rest = xs[0], xs[1], xs[2:]
        if mask_zero and use_mask:
            pre, post = pre.clone(), post.clone()
            pre[:, 3] = 0
            post[:, 3] = 0
        acc = 0
        for i, dims in enumerate(FLIPS):
            a, b = (pre.flip(dims), post.flip(dims)) if dims else (pre, post)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                p = to_probs(model, model(a, b, *rest))
            if i == 0:
                p_plain.append(p.cpu().numpy())
            acc = acc + p
        p_tta.append((acc / len(FLIPS)).cpu().numpy())
    return np.concatenate(p_plain), np.concatenate(p_tta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run folders or glob patterns")
    ap.add_argument("--mask-zero", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat)})
    for run in runs:
        out = run / "test_probs_tta.npz"
        if not (run / "results.json").exists() or not (run / "best.pt").exists():
            continue
        if out.exists() and not args.overwrite:
            print("exists", out)
            continue
        model, test, a, res = load(run, dev)
        pp, pt = predict(model, test, dev, clahe=bool(a.get("clahe")))
        # the plain pass must reproduce what train.py saved (same model, same data)
        ref = np.load(run / "test_predictions.npz")
        agree = float((ref["probs"].argmax(1) == pp.argmax(1)).mean())
        extra = {}
        if args.mask_zero and a.get("mask"):
            zp, zt = predict(model, test, dev, mask_zero=True, use_mask=True, clahe=bool(a.get("clahe")))
            extra = {"probs_plain_mask_zero": zp, "probs_tta_mask_zero": zt}
        np.savez_compressed(out, probs_plain=pp, probs_tta=pt, y=test.y, tile_id=test.tile_id, uid=test.uid,
                            disaster=test.disaster, area=test.area, agree_with_train=agree, **extra)
        print(f"{run.name}: plain acc {(pp.argmax(1) == test.y).mean():.4f}  tta acc {(pt.argmax(1) == test.y).mean():.4f}"
              f"  agreement with train.py {agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
