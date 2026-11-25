"""Test-time batch-norm adaptation (AdaBN) on the held-out disaster.

The networks were trained with batch-norm statistics from the training disasters. A new disaster
has different image statistics (other satellite pass, light, landscape, roof types), so here we
re-estimate only the batch-norm means and variances on the new disaster's own images. No labels and
no gradient steps are used, so a responder could do this on the day the post images arrive. This
is the "test-time batch-norm adaptation" idea from Benson & Ecker (2020) in our progress report.

    python -m xbd_damage.tta --runs "runs/siamese_michael_s?" "runs/post_only_michael_s?" --shards data/crops

For every run it writes runs/adabn/<run>/results.json and test_predictions.npz in the same format
as a training run, so xbd_damage.aggregate can compare before and after with the usual bootstrap:

    python -m xbd_damage.aggregate --name michael_adabn --group siamese=runs/siamese_michael_s? \
        siamese_adabn=runs/adabn/siamese_michael_s? --pairs siamese:siamese_adabn --out ...
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from .metrics import per_group, summarize
from .robustness import _norm, is_mask_run, load_model, to_float
from .utils import check_crop_size, load_shards, save_json


@torch.no_grad()
def predict_probs(model, X: np.ndarray, device, bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        pre, post = _norm(to_float(X[i:i + bs, 0], device)), _norm(to_float(X[i:i + bs, 1], device))
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            out.append(torch.softmax(model(pre, post).float(), dim=1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def adapt_bn(model, X: np.ndarray, device, bs: int = 128, seed: int = 0) -> int:
    """Replace every batch-norm layer's running mean / variance with the statistics of X."""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches instead of an exponential one
    model.eval()
    for m in bns:  # only the batch-norm layers collect statistics, dropout stays off
        m.train()
    order = np.random.default_rng(seed).permutation(len(X))
    for i in range(0, len(X), bs):
        idx = np.sort(order[i:i + bs])
        if len(idx) < 8:  # a tiny last batch would only add noise
            continue
        model(_norm(to_float(X[idx, 0], device)), _norm(to_float(X[idx, 1], device)))
    model.eval()
    return len(bns)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs or globs (image-only models)")
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--out", default="runs/adabn")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted({Path(p) for pat in a.runs for p in glob.glob(pat)
                   if (Path(p) / "results.json").exists() and (Path(p) / "best.pt").exists()})
    cache: dict = {}
    for run in runs:
        out = Path(a.out) / run.name
        if (out / "results.json").exists() and not a.force:
            print("skip", run)
            continue
        if is_mask_run(run):
            print("skip (trained with --mask, not supported here yet)", run)
            continue
        why = check_crop_size(json.loads((run / "results.json").read_text()), a.shards)
        if why:
            print("skip", run, "-", why)
            continue
        model, args = load_model(run, device)
        if args.get("context"):
            print("skip (context model)", run)
            continue
        key = tuple(args["test_disasters"])
        if key not in cache:
            cache.clear()
            cache[key] = load_shards(a.shards, list(key))
        d = cache[key]
        y = d["y"]
        before = predict_probs(model, d["X"], device)
        n_bn = adapt_bn(model, d["X"], device)
        after = predict_probs(model, d["X"], device)
        src = json.loads((run / "results.json").read_text())
        res = {"args": {**src["args"], "adabn": True, "source_run": str(run)},
               "best_val_macro_f1": src["best_val_macro_f1"], "train_seconds": src.get("train_seconds", 0.0),
               "bn_layers": n_bn,
               "test": summarize(y, after.argmax(1)),
               "test_per_disaster": per_group(y, after.argmax(1), d["disaster"]),
               "test_before": summarize(y, before.argmax(1))}
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "test_predictions.npz", probs=after, y=y, disaster=d["disaster"],
                            tile_id=d["tile_id"], uid=d["uid"], area=d["area"])
        save_json(res, out / "results.json")
        print(f"{run.name}: macro-F1 {res['test_before']['macro_f1']:.4f} -> {res['test']['macro_f1']:.4f} "
              f"({n_bn} batch-norm layers)", flush=True)


if __name__ == "__main__":
    main()
