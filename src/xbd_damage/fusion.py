"""Late fusion of the image model with the population context (multimodal run B), and the
test-time checks on it (run D).

Model: the image branch is the normal post_only / early / siamese network with its classification
head removed, so it outputs its embedding (512, or 1536 for siamese). The context vector
(3 standardised population features + a missing flag) goes through a small MLP (4 -> 32 -> 32).
The two are concatenated and a head of the same shape as the siamese head (Linear 256, ReLU,
dropout 0.3, Linear 4) makes the prediction. So run A (siamese) and run B (siamese + context) differ
only by the 32 extra inputs to the head and the context MLP.

Training happens through the normal trainer:
    python -m xbd_damage.train --model siamese --context data/context_ghsl.csv --context-dropout 0.3 ...

Run D (does the model actually use the context, and does it survive without it?):
    python -m xbd_damage.fusion check --runs runs/siamese_ctx_michael_s? --shards data/crops
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import summarize
from .models import build_model
from .utils import save_json

class ContextFusion(nn.Module):
    def __init__(self, image_model: str, ctx_dim: int, pretrained: bool = True, num_classes: int = 4,
                 upsample: int | None = None, ctx_hidden: int = 32, backbone: str = "resnet18",
                 mask: bool = False):
        super().__init__()
        self.image = build_model(image_model, pretrained, num_classes, upsample, backbone, mask=mask)
        self.in_ch_per_image = self.image.in_ch_per_image
        self.image.head = nn.Identity()  # keep the embedding, drop the image-only head
        self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                 nn.Linear(ctx_hidden, ctx_hidden), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.Linear(self.image.emb_dim + ctx_hidden, 256), nn.ReLU(inplace=True),
                                  nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, pre, post, ctx):
        return self.head(torch.cat([self.image(pre, post), self.ctx(ctx)], dim=1))


# ----------------------------------------------------------------------------------------- run D
@torch.no_grad()
def _predict(model, ds, device, ctx_mode: str, bs: int = 256, seed: int = 0, cols=None) -> np.ndarray:
    """ctx_mode: 'normal', 'missing' (features zeroed, flag set), 'shuffled' (another building's context)
    or 'without_<group>' (only the columns in `cols` set to 0, which is the training mean after
    standardising, so the model sees an average value for that group and the real value for the rest)."""
    ctx_all = ds.ctx.clone()
    if ctx_mode.startswith("without_"):
        ctx_all[:, cols] = 0.0
    elif ctx_mode == "missing":
        ctx_all[:, :-1] = 0.0
        ctx_all[:, -1] = 1.0
    elif ctx_mode == "shuffled":
        g = torch.Generator().manual_seed(seed)
        ctx_all = ctx_all[torch.randperm(len(ctx_all), generator=g)]
    preds, start = [], 0
    for pre, post, _, _ in DataLoader(ds, batch_size=bs, shuffle=False):
        c = ctx_all[start:start + len(pre)]
        start += len(pre)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(pre.to(device), post.to(device), c.to(device))
        preds.append(logits.float().argmax(1).cpu().numpy())
    return np.concatenate(preds)


def cmd_check(args) -> None:
    from .datasets import make_datasets

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted(Path(p) for pat in args.runs for p in glob.glob(pat) if (Path(p) / "best.pt").exists())
    for run in runs:
        out = run / "context_check.json"
        if out.exists() and not args.force:
            print("skip", run)
            continue
        a = json.loads((run / "results.json").read_text())["args"]
        ctx_cfg = {"path": a["context"], "features": a["context_features"], "dropout": 0.0,
                   "mask_disasters": a.get("context_mask")}
        ds = make_datasets(args.shards, a["test_disasters"], a["val_frac"], a["seed"], context=ctx_cfg,
                           use_mask=a.get("mask", False))["test"]
        model = ContextFusion(a["model"], ds.ctx.shape[1], pretrained=False, upsample=a.get("upsample"),
                              backbone=a.get("backbone", "resnet18"), mask=a.get("mask", False))
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
        model.to(device).eval()
        y = ds.y
        res = {"run": str(run)}
        modes = {"normal": None, "missing": None, "shuffled": None}
        if a["context_features"] in ("generic", "generic_type"):
            # one feature group at a time, to see what each part of the context layer adds
            import pandas as pd

            prefixes = ("f_", "t_") if a["context_features"] == "generic_type" else ("f_",)
            cols = [c for c in pd.read_csv(a["context"], nrows=0).columns if c.startswith(prefixes)]
            groups = {"terrain": ("f_elev", "f_slope"), "hazard": ("f_hz",), "type": ("t_",)}
            for g, pre_ in groups.items():
                idx = [i for i, c in enumerate(cols) if c.startswith(pre_)]
                if idx:
                    modes[f"without_{g}"] = idx
        for mode, cols_ in modes.items():
            pred = _predict(model, ds, device, mode, cols=cols_)
            s = summarize(y, pred)
            res[mode] = {"macro_f1": s["macro_f1"], "accuracy": s["accuracy"], "damage_f1": s["damage_f1"],
                         "f1": [s["per_class"][c]["f1"] for c in s["per_class"]], "pred": pred.tolist()}
        base = np.array(res["normal"]["pred"])
        for mode in modes:
            if mode != "normal":
                res[mode]["changed_predictions"] = float((np.array(res[mode]["pred"]) != base).mean())
        for mode in modes:
            res[mode].pop("pred")
        save_json(res, out)
        print(run.name, {m: round(res[m]["macro_f1"], 4) for m in modes},
              "changed:", {m: round(res[m]["changed_predictions"], 3) for m in modes if m != "normal"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--shards", default="data/crops")
    c.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cmd_check(args)


if __name__ == "__main__":
    main()
