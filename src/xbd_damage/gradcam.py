"""Grad-CAM saliency for trained damage models (post_only and siamese; early also works).

Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps (ResNet-18 ``layer4``)
by the gradient of the predicted class score and keeps the positive part: bright = regions whose
features pushed the model towards its prediction. For the siamese model the shared encoder runs on
pre and post separately, so we get one map per branch.

Outputs, for two runs evaluated on the same test buildings:
  gradcam_agree.png     buildings where both models are right / both are wrong (one row each per class)
  gradcam_disagree.png  buildings where only one model is right
  gradcam_stats.json    share of saliency on the building (central part of the crop) for random test
                        buildings, split by correct / wrong

Usage:
    python -m xbd_damage.gradcam --runs runs/post_only runs/siamese --shards data/crops --out reports/gradcam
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
import torch.nn.functional as F

from .datasets import CropPairs
from .labels import DAMAGE_CLASSES
from .models import build_model, require_no_mask
from .utils import load_shards, save_json

SHORT = ["no", "minor", "major", "destr."]


def gradcam(model, pre: torch.Tensor, post: torch.Tensor, target: torch.Tensor | None = None):
    """Grad-CAM maps at input-crop resolution.

    Returns (cams, pred): cams is a dict branch -> (N, H, W) array scaled to [0, 1] per map
    ("post" for every model, plus "pre" when the encoder also runs on the pre crop separately);
    pred is the predicted class. ``target`` defaults to the predicted class.
    """
    acts = []

    def keep(module, inp, out):  # must return None, or the hook replaces the layer output
        out.retain_grad()
        acts.append(out)

    hook = model.enc.layer4.register_forward_hook(keep)
    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model(pre, post)
    hook.remove()
    pred = logits.argmax(1)
    tgt = pred if target is None else target
    logits.gather(1, tgt[:, None]).sum().backward()
    a = acts[0]
    w = a.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=post.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / cam.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
    cam = cam.detach().cpu().numpy()
    n = len(pre)
    cams = {"pre": cam[:n], "post": cam[n:]} if len(cam) == 2 * n else {"post": cam}
    return cams, pred.detach().cpu().numpy()


def center_fraction(cams: np.ndarray, context: float = 1.5) -> np.ndarray:
    """Share of saliency inside the central square of side S/context (where the building sits)."""
    s = cams.shape[-1]
    half = s / context / 2
    lo, hi = int(round(s / 2 - half)), int(round(s / 2 + half))
    tot = cams.sum(axis=(1, 2))
    return np.where(tot > 0, cams[:, lo:hi, lo:hi].sum(axis=(1, 2)) / np.maximum(tot, 1e-12), np.nan)


def _load(run: Path, device):
    args = json.loads((run / "results.json").read_text())["args"]
    require_no_mask(args, "gradcam")
    model = build_model(args["model"], pretrained=False, upsample=args["upsample"]).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    return model, args


def _cams_for(model, ds: CropPairs, idx: np.ndarray, device, batch: int = 64):
    out, preds = {}, []
    for i in range(0, len(idx), batch):
        items = [ds[int(j)] for j in idx[i:i + batch]]
        pre = torch.stack([t[0] for t in items]).to(device)
        post = torch.stack([t[1] for t in items]).to(device)
        cams, pred = gradcam(model, pre, post)
        preds.append(pred)
        for k, v in cams.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}, np.concatenate(preds)


def _grid(rows, names, path: Path, title: str) -> None:
    """rows: list of dicts with images and cams. Columns: pre, post, then one overlay per model branch."""
    cols = ["pre", "post"] + [f"{n}: {b}" for n, bs in names for b in bs]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(1.75 * len(cols), 1.9 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        imgs = [row["pre_img"], row["post_img"]]
        overlays = [(row["pre_img"] if b == "pre" else row["post_img"], row["cams"][n][b])
                    for n, bs in names for b in bs]
        for c in range(len(cols)):
            ax = axes[r, c]
            ax.axis("off")
            if c < 2:
                ax.imshow(imgs[c])
            else:
                img, cam = overlays[c - 2]
                ax.imshow(img)
                ax.imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1)
            if r == 0:
                ax.set_title(cols[c], fontsize=7)
        axes[r, 0].text(-6, 32, row["label"], fontsize=6.5, ha="right", va="center")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.subplots_adjust(left=0.17)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs=2, required=True, help="two run dirs (e.g. post_only and siamese) on the same split")
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--n-stats", type=int, default=1000, help="random test buildings for the saliency statistics")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = [Path(r) for r in args.runs]
    models, margs = zip(*(_load(r, device) for r in runs))
    names = [a["model"] for a in margs]
    if margs[0]["test_disasters"] != margs[1]["test_disasters"]:
        raise SystemExit("the two runs were tested on different disasters")
    data = load_shards(args.shards, margs[0]["test_disasters"])
    ds = CropPairs(data, np.ones(len(data["y"]), dtype=bool))
    y = ds.y
    preds = []
    for run in runs:  # stored test predictions, aligned by uid
        z = np.load(run / "test_predictions.npz")
        order = {(t, u): i for i, (t, u) in enumerate(zip(z["tile_id"], z["uid"]))}
        idx = np.array([order[(t, u)] for t, u in zip(ds.tile_id, ds.uid)])
        preds.append(z["probs"].argmax(1)[idx])
    ok = [p == y for p in preds]
    rng = np.random.default_rng(args.seed)

    groups = {"both right": ok[0] & ok[1], "both wrong": ~ok[0] & ~ok[1],
              f"only {names[0]} right": ok[0] & ~ok[1], f"only {names[1]} right": ~ok[0] & ok[1]}
    chosen = {}
    for g, m in groups.items():
        for c in range(4):
            cand = np.flatnonzero(m & (y == c))
            if len(cand):
                chosen[(g, c)] = int(rng.choice(cand))
    sel = np.array(list(chosen.values()))
    cams, cam_preds = {}, {}
    for name, model in zip(names, models):
        cams[name], cam_preds[name] = _cams_for(model, ds, sel, device)
    for name, p in zip(names, preds):  # Grad-CAM forward must reproduce the stored predictions
        assert (cam_preds[name] == p[sel]).all(), f"{name}: Grad-CAM predictions differ from stored ones"

    branches = [(n, ["pre", "post"] if "pre" in cams[n] else ["post"]) for n in names]
    rows = []
    for k, ((g, c), i) in enumerate(chosen.items()):
        label = (f"{g}\ntrue: {DAMAGE_CLASSES[c]}\n" +
                 "\n".join(f"{n}: {SHORT[cam_preds[n][k]]}" for n in names))
        rows.append({"group": g, "label": label, "pre_img": data["X"][i, 0], "post_img": data["X"][i, 1],
                     "cams": {n: {b: cams[n][b][k] for b in cams[n]} for n in names}})
    test_name = "+".join(margs[0]["test_disasters"])
    agree = [r for r in rows if r["group"] in ("both right", "both wrong")]
    disagree = [r for r in rows if r["group"] not in ("both right", "both wrong")]
    _grid(agree, branches, out / "gradcam_agree.png",
          f"Grad-CAM ({test_name}): buildings both models get right / wrong. Overlay = predicted class")
    _grid(disagree, branches, out / "gradcam_disagree.png",
          f"Grad-CAM ({test_name}): buildings where only one model is right. Overlay = predicted class")

    stat_idx = rng.choice(len(y), min(args.n_stats, len(y)), replace=False)
    stats = {"n": int(len(stat_idx)), "uniform_center_fraction": float((1 / 1.5) ** 2),
             "selected": [{"group": g, "class": DAMAGE_CLASSES[c], "uid": str(ds.uid[i])} for (g, c), i in chosen.items()],
             "models": {}}
    for name, model, p in zip(names, models, preds):
        cm, _ = _cams_for(model, ds, stat_idx, device)
        right = p[stat_idx] == y[stat_idx]
        s = {}
        for b, v in cm.items():
            f = center_fraction(v)
            s[b] = {"frac_empty_map": float(np.isnan(f).mean()),  # no positive evidence in this branch
                    "all": float(np.nanmean(f)), "correct": float(np.nanmean(f[right])),
                    "wrong": float(np.nanmean(f[~right])),
                    "by_true_class": {DAMAGE_CLASSES[c]: float(np.nanmean(f[y[stat_idx] == c]))
                                      for c in range(4) if (y[stat_idx] == c).any()}}
        stats["models"][name] = s
        print(name, json.dumps(s))
    save_json(stats, out / "gradcam_stats.json")


if __name__ == "__main__":
    main()
