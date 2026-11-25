"""Is the poor major-damage performance on the held-out disaster linked to which disasters supply
major-damage examples in training (e.g. floods)? Correlational evidence only, no retraining.

Produces, for a finished run:
  1. class counts per *training* disaster (train split only) and each disaster's share of major-damage;
  2. per-disaster validation metrics of the model (where does it recognise major-damage?);
  3. nearest neighbours: for groups of test buildings (true major, wrongly predicted major, ...), which
     training disasters / labels their k nearest training buildings come from, in the model's
     penultimate feature space (cosine similarity);
  4. a figure with post-disaster crops of major-damage from chosen training disasters next to test cases.

Shards are processed one at a time, so it runs in little RAM.

Usage:
    python -m xbd_damage.major_analysis --run runs/post_only --shards data/crops --out reports/major
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import CropPairs
from .labels import DAMAGE_CLASSES
from .metrics import summarize
from .models import build_model, require_no_mask
from .splits import split_mask
from .utils import save_json

MAJOR = DAMAGE_CLASSES.index("major-damage")


@torch.no_grad()
def penultimate(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """Input of the model's last Linear layer (L2-normalised) and the softmax probabilities."""
    last = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
    feats = []
    hook = last.register_forward_hook(lambda mod, inp, out: feats.append(inp[0].float()))
    model.eval()
    probs = []
    for pre, post, _ in loader:
        probs.append(torch.softmax(model(pre.to(device), post.to(device)).float(), 1).cpu())
    hook.remove()
    f = torch.nn.functional.normalize(torch.cat(feats), dim=1).cpu().numpy()
    return f, torch.cat(probs).numpy()


def knn_sources(query: np.ndarray, bank: np.ndarray, k: int, chunk: int = 1024) -> np.ndarray:
    """Indices (len(query), k) of the k most cosine-similar rows of ``bank`` (rows are L2-normalised)."""
    b = torch.from_numpy(bank)
    out = []
    for i in range(0, len(query), chunk):
        sim = torch.from_numpy(query[i:i + chunk]) @ b.T
        out.append(sim.topk(k, dim=1).indices.numpy())
    return np.concatenate(out) if out else np.zeros((0, k), dtype=np.int64)


def neighbour_summary(nn_idx: np.ndarray, bank_disaster: np.ndarray, bank_y: np.ndarray,
                      groups: list[str]) -> dict:
    """Share of neighbours per disaster, per label, and per (disaster group, label)."""
    if nn_idx.size == 0:
        return {"n": 0}
    d, y = bank_disaster[nn_idx].ravel(), bank_y[nn_idx].ravel()
    in_group = np.isin(d, groups)
    return {
        "n": int(len(nn_idx)),
        "disaster_share": {str(u): float((d == u).mean()) for u in np.unique(bank_disaster)},
        "label_share": {c: float((y == i).mean()) for i, c in enumerate(DAMAGE_CLASSES)},
        "group_share": float(in_group.mean()),
        "group_major_share": float((in_group & (y == MAJOR)).mean()),
        "other_major_share": float((~in_group & (y == MAJOR)).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--group", nargs="+", default=["hurricane-harvey", "hurricane-florence", "midwest-flooding"],
                    help="training disasters whose role is tested (default: xBD type 'flooding')")
    ap.add_argument("--gallery-disasters", nargs="+", default=["hurricane-harvey", "hurricane-florence",
                                                               "hurricane-matthew"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targs = json.loads((run / "results.json").read_text())["args"]
    require_no_mask(targs, "major_analysis")
    test_set = set(targs["test_disasters"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(targs["model"], pretrained=False, upsample=targs["upsample"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    rng = np.random.default_rng(args.seed)

    report = {"run": str(run), "model": targs["model"], "group": args.group, "k": args.k,
              "train_counts": {}, "val_per_disaster": {}}
    bank_f, bank_d, bank_y, test_parts, gallery = [], [], [], [], {}
    for f in sorted(Path(args.shards).glob("*.npz")):
        name = f.stem
        with np.load(f) as z:
            shard = {k: z[k] for k in ("X", "y", "tile_id", "uid", "area")}
        shard["disaster"] = np.full(len(shard["y"]), name)
        masks = {s: split_mask(shard["disaster"], shard["tile_id"], s, targs["test_disasters"],
                               targs["val_frac"], targs["seed"]) for s in ("train", "val", "test")}
        for split, m in masks.items():
            if not m.any():
                continue
            feats, probs = penultimate(model, DataLoader(CropPairs(shard, m), batch_size=args.batch_size), device)
            y = shard["y"][m]
            if split == "train":
                report["train_counts"][name] = np.bincount(y, minlength=4).tolist()
                bank_f.append(feats), bank_d.append(shard["disaster"][m]), bank_y.append(y)
                if name in args.gallery_disasters:
                    idx = np.flatnonzero(m)[y == MAJOR]
                    gallery[name] = shard["X"][rng.choice(idx, min(8, len(idx)), replace=False), 1]
            elif split == "val":
                report["val_per_disaster"][name] = summarize(y, probs.argmax(1))
            else:
                test_parts.append({"feats": feats, "probs": probs, "y": y, "X_post": shard["X"][m][:, 1]})
        del shard

    counts = np.array(list(report["train_counts"].values()))
    names = list(report["train_counts"])
    report["major_share_by_train_disaster"] = dict(zip(names, (counts[:, MAJOR] / counts[:, MAJOR].sum()).tolist()))
    report["group_share_of_train_major"] = float(sum(report["major_share_by_train_disaster"][n]
                                                     for n in names if n in args.group))
    report["group_share_of_train_all"] = float(counts[[n in args.group for n in names]].sum() / counts.sum())

    bank_f, bank_d, bank_y = np.concatenate(bank_f), np.concatenate(bank_d), np.concatenate(bank_y)
    tf = np.concatenate([p["feats"] for p in test_parts])
    ty = np.concatenate([p["y"] for p in test_parts])
    tpred = np.concatenate([p["probs"] for p in test_parts]).argmax(1)
    tX = np.concatenate([p["X_post"] for p in test_parts])
    nn_idx = knn_sources(tf, bank_f, args.k)
    groups = {
        "true_major_correct": (ty == MAJOR) & (tpred == MAJOR),
        "true_major_missed": (ty == MAJOR) & (tpred != MAJOR),
        "pred_major_wrong": (tpred == MAJOR) & (ty != MAJOR),
        **{f"true_{c}": ty == i for i, c in enumerate(DAMAGE_CLASSES)},
    }
    report["test_true_major_predicted_as"] = {
        c: int(((ty == MAJOR) & (tpred == i)).sum()) for i, c in enumerate(DAMAGE_CLASSES)}
    report["test_pred_major_wrong_true_class"] = {
        c: int(((tpred == MAJOR) & (ty == i)).sum()) for i, c in enumerate(DAMAGE_CLASSES) if i != MAJOR}
    report["neighbours"] = {g: neighbour_summary(nn_idx[m], bank_d, bank_y, args.group) for g, m in groups.items()}
    save_json(report, out / "major_analysis.json")

    rows = [(f"train major: {n}", gallery[n]) for n in args.gallery_disasters if n in gallery]
    for g in ("true_major_correct", "true_major_missed", "pred_major_wrong"):
        idx = np.flatnonzero(groups[g])
        rows.append((f"test {g.replace('_', ' ')}", tX[rng.choice(idx, min(8, len(idx)), replace=False)]))
    fig, axes = plt.subplots(len(rows), 8, figsize=(13, 1.85 * len(rows)), squeeze=False)
    for r, (title, imgs) in enumerate(rows):
        for c in range(8):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(imgs):
                ax.imshow(imgs[c])
        axes[r, 0].set_title(title, fontsize=8, loc="left")
    fig.suptitle(f"Post-disaster crops: training major-damage vs {', '.join(sorted(test_set))} test cases "
                 f"({targs['model']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "major_gallery.png", dpi=120)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ("group_share_of_train_major", "group_share_of_train_all",
                                             "test_true_major_predicted_as")}, indent=1))


if __name__ == "__main__":
    main()
