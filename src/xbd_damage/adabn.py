"""Test-time batch-norm adaptation (AdaBN, Li et al. 2016), TECHNICAL_NOTES 31.22.

When a disaster happens its images are available, but its labels are not. AdaBN re-estimates every
batch-norm mean / variance on the new disaster's own (unlabelled) crops before predicting, so the
network's internal normalisation matches that disaster's colours, lighting and sensor. No label and
no gradient step is used; each disaster in the target split is adapted separately.

    python -m xbd_damage.adabn --runs "..\\xbd_work\\runs\\s1_ref96_michael_s*" --target val
    -> <run>/adabn_val.npz : probs_plain, probs_tta (unadapted), probs_plain_adabn, probs_tta_adabn, y, uid,
                             tile_id, disaster
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .batches import FastBatches
from .datasets import make_datasets
from .models import build_model
from .train import recompute_bn
from .tta_eval import predict


def subset(ds, keep: np.ndarray):
    """Rows ``keep`` (boolean over ds) of a CropPairs split, without copying the crops."""
    s = copy.copy(ds)
    for k in ("idx", "y", "disaster", "tile_id", "uid", "area"):
        setattr(s, k, getattr(ds, k)[keep])
    s.augment = False
    return s


def load(run: Path, device):
    res = json.loads((run / "results.json").read_text())
    a = res["args"]
    if a.get("context"):
        raise SystemExit("adabn: context runs are not supported")
    ds = make_datasets(a["shards"], a["test_disasters"], a["val_frac"], a["seed"],
                       exclude_train=a.get("exclude_train"), random_split=a.get("random_split"),
                       train_frac=a.get("train_frac", 1.0), val_disasters=a.get("val_disasters"),
                       use_mask=a.get("mask", False), diag_tile_val=a.get("diag_tile_val", False))
    tv = a.get("two_view")
    model = build_model(a["model"], False, 3 if a.get("ordinal") else 4, a.get("upsample"),
                        a.get("backbone", "resnet18"), mask=a.get("mask", False), views=(1.0, tv) if tv else (1.0,))
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.ordinal = bool(a.get("ordinal"))
    return model.to(device).eval(), ds, a


def adapt_and_predict(model, split, device, clahe: bool = False):
    """Per disaster: copy the model, re-estimate BN on that disaster's crops, predict (plain + TTA)."""
    n, k = len(split), None
    out_p, out_t = None, None
    for d in np.unique(split.disaster):
        keep = split.disaster == d
        part = subset(split, keep)
        m = copy.deepcopy(model)
        recompute_bn(m, FastBatches(part, 256, False, device, augment=False, clahe=clahe), device,
                     device.type == "cuda")
        p, t = predict(m, part, device, clahe=clahe)
        if out_p is None:
            k = p.shape[1]
            out_p, out_t = np.zeros((n, k), np.float32), np.zeros((n, k), np.float32)
        out_p[keep], out_t[keep] = p, t
    return out_p, out_t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--target", choices=["val", "test"], required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for run in sorted({Path(p) for pat in args.runs for p in glob.glob(pat)}):
        out = run / f"adabn_{args.target}.npz"
        if not (run / "best.pt").exists() or not (run / "results.json").exists():
            continue
        if out.exists() and not args.overwrite:
            print("exists", out)
            continue
        model, ds, a = load(run, dev)
        split = ds[args.target]
        clahe = bool(a.get("clahe"))
        pp, pt = predict(model, split, dev, clahe=clahe)
        ap_, at_ = adapt_and_predict(model, split, dev, clahe=clahe)
        np.savez_compressed(out, probs_plain=pp, probs_tta=pt, probs_plain_adabn=ap_, probs_tta_adabn=at_,
                            y=split.y, uid=split.uid, tile_id=split.tile_id, disaster=split.disaster)
        acc = lambda p: float((p.argmax(1) == split.y).mean())  # noqa: E731
        print(f"{run.name} [{args.target}]: acc plain {acc(pp):.4f} -> adabn {acc(ap_):.4f}; "
              f"tta {acc(pt):.4f} -> adabn {acc(at_):.4f}", flush=True)


if __name__ == "__main__":
    main()
