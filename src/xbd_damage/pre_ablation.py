"""Does a trained model actually use the pre-disaster image? Test-time ablation, no retraining.

The test set is scored three times with the trained checkpoint:
    original  : unchanged pre/post pairs (must reproduce results.json)
    zeros     : pre crop replaced by a black image (all pixels 0 before normalisation)
    shuffled  : pre crop replaced by the pre crop of a random *other* test building (fixed seed)
If the scores barely move, the model is effectively ignoring the pre image.

Usage:
    python -m xbd_damage.pre_ablation --run runs/siamese --shards data/crops --out runs/siamese/pre_ablation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .datasets import MEAN, STD, CropPairs
from .metrics import summarize
from .models import build_model, require_no_mask
from .train import predict
from .utils import load_shards, save_json

MODES = ("original", "zeros", "shuffled")


def derangement(n: int, seed: int = 0) -> np.ndarray:
    """Random permutation with no fixed points (every building gets another building's pre crop)."""
    perm = np.random.default_rng(seed).permutation(n)
    for i in range(n):  # swap each fixed point with its neighbour; a swap never creates a new one
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    return perm


class PreAblated(Dataset):
    def __init__(self, base: CropPairs, mode: str, seed: int = 0):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.base, self.mode = base, mode
        self.perm = derangement(len(base), seed) if mode == "shuffled" else None
        self.black = (torch.zeros(3, 1, 1) - MEAN) / STD

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        pre, post, y = self.base[i]
        if self.mode == "zeros":
            pre = self.black.expand_as(pre).clone()
        elif self.mode == "shuffled":
            pre = self.base[int(self.perm[i])][0]
        return pre, post, y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    train_args = json.loads((run / "results.json").read_text())["args"]
    require_no_mask(train_args, "pre_ablation")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(train_args["model"], pretrained=False, upsample=train_args["upsample"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))

    data = load_shards(args.shards, train_args["test_disasters"])
    base = CropPairs(data, np.ones(len(data["y"]), dtype=bool))
    results = {"run": str(run), "model": train_args["model"], "modes": {}}
    for mode in MODES:
        loader = DataLoader(PreAblated(base, mode, args.seed), batch_size=args.batch_size, num_workers=0)
        probs, y = predict(model, loader, device)
        pred = probs.argmax(1)
        if mode == "original":
            pred0 = pred
        s = summarize(y, pred)
        s["frac_pred_changed"] = float((pred != pred0).mean())  # vs the unablated predictions
        s["pred_counts"] = np.bincount(pred, minlength=4).tolist()
        results["modes"][mode] = s
        print(f"{train_args['model']:9s} {mode:9s} macro-F1={s['macro_f1']:.4f} damage-F1={s['damage_f1']:.4f} "
              f"acc={s['accuracy']:.4f} changed={s['frac_pred_changed']:.4f} F1/class="
              + " ".join(f"{c['f1']:.4f}" for c in s["per_class"].values()) + f" pred_counts={s['pred_counts']}")
    save_json(results, args.out or run / "pre_ablation.json")


if __name__ == "__main__":
    main()
