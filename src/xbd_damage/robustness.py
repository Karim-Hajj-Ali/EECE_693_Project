"""Robustness of trained models on the held-out disaster: image corruptions, colour matching and
adversarial attacks. No retraining, it only re-scores the test set with a modified input.

Two steps:

    # 1) score every checkpoint (writes <run>/robustness.json, skips runs that already have one)
    python -m xbd_damage.robustness run --runs runs/*_michael_s? runs/*_fires_s? --shards data/crops

    # 2) average over seeds and draw the figures
    python -m xbd_damage.robustness report --name michael \
        --group post_only=runs/post_only_michael_s? early=runs/early_michael_s? siamese=runs/siamese_michael_s? \
        --shards data/crops --out reports/results/robustness_michael --fig-dir reports/figures

What gets changed
-----------------
Only the POST-disaster image is corrupted. The pre image is an archive image that a responder
already has, while the post image is the new acquisition that may come in hazy, compressed or
slightly off. Every model sees exactly the same corrupted images (the random parts are seeded per
corruption and severity), so differences between models are paired.

  noise         additive Gaussian noise, sigma 0.02 .. 0.18 (pixel range 0..1)
  blur          Gaussian blur, sigma 0.5 .. 3 px (on the 64 px crop)
  jpeg          JPEG re-compression, quality 80 .. 8
  brightness    +0.05 .. +0.40 added to every pixel
  contrast      contrast scaled by 0.8 .. 0.2 around the image mean
  haze          blend with a bright haze layer, 10% .. 50%
  misalign      post shifted 1 .. 8 px in a random direction (bad co-registration)
  occlusion     a cloud-like bright square covering 5% .. 45% of the crop

  colour_match  post histogram-matched to its own pre image, per channel (tests the progress-report
                hypothesis that some false alarms come from lighting / sensor colour differences)

Adversarial (on a fixed subset of test buildings, fp32, inputs kept in the valid 0..1 range):
  fgsm / pgd    untargeted attacks on the post image, eps = 0.5 .. 8 / 255
  pgd_hide      targeted PGD that tries to make DAMAGED buildings look "no-damage", the most
                harmful thing someone could do to an aid-allocation pipeline
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .datasets import MEAN, STD
from .labels import DAMAGE_CLASSES
from .metrics import summarize
from .models import build_model, require_no_mask
from .utils import check_crop_size, load_shards, save_json

SEVERITIES = {
    "noise": [0.02, 0.04, 0.08, 0.12, 0.18],
    "blur": [0.5, 1.0, 1.5, 2.0, 3.0],
    "jpeg": [80, 50, 30, 15, 8],
    "brightness": [0.05, 0.1, 0.2, 0.3, 0.4],
    "contrast": [0.8, 0.65, 0.5, 0.35, 0.2],
    "haze": [0.1, 0.2, 0.3, 0.4, 0.5],
    "misalign": [1, 2, 4, 6, 8],
    "occlusion": [0.05, 0.1, 0.2, 0.3, 0.45],
}
EPS = [0.5, 1, 2, 4, 8]  # in 1/255 units
PRETTY = {"noise": "Gaussian noise", "blur": "blur", "jpeg": "JPEG compression", "brightness": "brightness",
          "contrast": "contrast loss", "haze": "haze", "misalign": "pre/post misalignment", "occlusion": "cloud occlusion"}


# ----------------------------------------------------------------------------------------- corruptions
def _gen(name: str, sev_idx: int, batch_idx: int, device) -> torch.Generator:
    """Same random numbers for every model, so all models see identical corrupted images."""
    g = torch.Generator(device=device)
    g.manual_seed(sum(map(ord, name)) * 1000 + sev_idx * 100003 + batch_idx)
    return g


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(t**2) / (2 * sigma**2))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def shift_images(x: torch.Tensor, pixels: float, g: torch.Generator) -> torch.Tensor:
    """Translate every image by `pixels` in its own random direction, zero padding (bilinear)."""
    n, _, h, w = x.shape
    ang = torch.rand(n, generator=g, device=x.device) * 2 * math.pi
    theta = torch.zeros(n, 2, 3, device=x.device, dtype=x.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2] = 2 * pixels * torch.cos(ang) / w
    theta[:, 1, 2] = 2 * pixels * torch.sin(ang) / h
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def occlude(x: torch.Tensor, frac: float, g: torch.Generator) -> torch.Tensor:
    n, _, h, w = x.shape
    side = max(1, int(round(math.sqrt(frac) * h)))
    y0 = (torch.rand(n, generator=g, device=x.device) * (h - side + 1)).long().view(n, 1, 1)
    x0 = (torch.rand(n, generator=g, device=x.device) * (w - side + 1)).long().view(n, 1, 1)
    yy = torch.arange(h, device=x.device).view(1, h, 1)
    xx = torch.arange(w, device=x.device).view(1, 1, w)
    m = ((yy >= y0) & (yy < y0 + side) & (xx >= x0) & (xx < x0 + side)).unsqueeze(1).to(x.dtype)
    cloud = 0.88 + 0.05 * torch.randn(x.shape, generator=g, device=x.device, dtype=x.dtype)
    return x * (1 - m) + cloud.clamp(0, 1) * m


def jpeg_uint8(post: np.ndarray, quality: int) -> np.ndarray:
    """JPEG round-trip of uint8 images (N, S, S, 3)."""
    out = np.empty_like(post)
    for i, im in enumerate(post):
        buf = io.BytesIO()
        Image.fromarray(im).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


def histogram_match(src: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Give each channel of `src` the exact value distribution of the same channel of `ref`."""
    n, c, h, w = src.shape
    s, r = src.reshape(n, c, -1), ref.reshape(n, c, -1)
    ranks = s.argsort(-1).argsort(-1)
    return r.sort(-1).values.gather(-1, ranks).reshape(n, c, h, w)


def corrupt(post: torch.Tensor, name: str, sev: float, g: torch.Generator) -> torch.Tensor:
    """post: (N, 3, S, S) float in 0..1. Returns a corrupted copy (jpeg is handled separately)."""
    if name == "noise":
        return (post + sev * torch.randn(post.shape, generator=g, device=post.device, dtype=post.dtype)).clamp(0, 1)
    if name == "blur":
        return gaussian_blur(post, sev).clamp(0, 1)
    if name == "brightness":
        return (post + sev).clamp(0, 1)
    if name == "contrast":
        mu = post.mean(dim=(1, 2, 3), keepdim=True)
        return ((post - mu) * sev + mu).clamp(0, 1)
    if name == "haze":
        return post * (1 - sev) + 0.85 * sev
    if name == "misalign":
        return shift_images(post, sev, g)
    if name == "occlusion":
        return occlude(post, sev, g)
    raise ValueError(name)


# ----------------------------------------------------------------------------------------- scoring
def _norm(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def to_float(x_uint8: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(x_uint8).to(device).permute(0, 3, 1, 2).float().div_(255.0)


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    s = summarize(y, pred)
    nod = y == 0
    dmg = y > 0
    return {
        "macro_f1": s["macro_f1"], "damage_f1": s["damage_f1"], "accuracy": s["accuracy"],
        "f1": [s["per_class"][c]["f1"] for c in DAMAGE_CLASSES],
        "false_alarm_rate": float((pred[nod] > 0).mean()) if nod.any() else float("nan"),
        "missed_damage_rate": float((pred[dmg] == 0).mean()) if dmg.any() else float("nan"),
        "predicted_damaged_share": float((pred > 0).mean()),
    }


class WithContext(torch.nn.Module):
    """Wraps a ContextFusion model so it can be called like an image model, model(pre, post).

    Before each call, ``rows`` is set to the test-set indices of the batch so the right population
    context is attached. The context itself is never corrupted here: the question is whether a
    clean second modality helps when the image gets worse.
    """

    def __init__(self, model, ctx: torch.Tensor):
        super().__init__()
        self.model, self.ctx, self.rows = model, ctx, None

    def forward(self, pre, post):
        return self.model(pre, post, self.ctx[torch.as_tensor(self.rows, device=self.ctx.device)])


def is_mask_run(run: Path) -> bool:
    return bool(json.loads((Path(run) / "results.json").read_text())["args"].get("mask"))


def load_model(run: Path, device):
    res = json.loads((run / "results.json").read_text())
    args = res["args"]
    require_no_mask(args, "robustness")
    if args.get("context"):
        from .fusion import ContextFusion

        ctx_dim = len(res["context_stats"]["mean"]) + 1  # features + missing flag
        model = ContextFusion(args["model"], ctx_dim, pretrained=False, upsample=args.get("upsample"),
                              backbone=args.get("backbone", "resnet18"))
    else:
        model = build_model(args["model"], pretrained=False, num_classes=4, upsample=args.get("upsample"),
                            backbone=args.get("backbone", "resnet18"))
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    return model.to(device).eval(), args


def attach_context(model, run: Path, data: dict, device) -> WithContext:
    """Build the standardised context for the test buildings exactly as in training."""
    from .datasets import context_matrix

    res = json.loads((run / "results.json").read_text())
    a, st = res["args"], res["context_stats"]
    C = context_matrix(data, a["context"], a.get("context_features", "log"), a.get("context_mask"))
    mu, sd = np.asarray(st["mean"]), np.asarray(st["std"])
    C[:, :-1] = np.nan_to_num(np.where(C[:, -1:] == 1, 0.0, (C[:, :-1] - mu) / sd))
    C[:, :-1][:, sd < 1e-5] = 0.0  # same rule as in make_datasets
    return WithContext(model, torch.from_numpy(C.astype(np.float32)).to(device)).eval()


def _set_rows(model, rows) -> None:
    if isinstance(model, WithContext):
        model.rows = rows


@torch.no_grad()
def predict_batches(model, pre_u8: np.ndarray, post_u8: np.ndarray, device, bs: int,
                    transform=None, name: str = "", sev_idx: int = 0, rows: np.ndarray | None = None) -> np.ndarray:
    """rows: test-set index of each input row (only needed for context models; default 0..n-1)."""
    rows = np.arange(len(pre_u8)) if rows is None else rows
    preds = []
    for b, i in enumerate(range(0, len(pre_u8), bs)):
        pre = to_float(pre_u8[i:i + bs], device)
        post = to_float(post_u8[i:i + bs], device)
        if transform is not None:
            post = transform(pre, post, _gen(name, sev_idx, b, device))
        _set_rows(model, rows[i:i + bs])
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(_norm(pre), _norm(post))
        preds.append(logits.float().argmax(1).cpu().numpy())
    return np.concatenate(preds)


def attack(model, pre, post, y, eps: float, steps: int, target: int | None = None) -> torch.Tensor:
    """L-inf FGSM (steps=1) or PGD on the post image in 0..1 pixel space. Returns the attacked post."""
    alpha = eps if steps == 1 else eps / 4
    adv = post.clone()
    if steps > 1:  # random start, standard for PGD
        adv = (adv + torch.empty_like(adv).uniform_(-eps, eps)).clamp(0, 1)
    tgt = torch.full_like(y, target) if target is not None else y
    for _ in range(steps):
        adv.requires_grad_(True)
        loss = F.cross_entropy(model(_norm(pre), _norm(adv)), tgt)
        grad, = torch.autograd.grad(loss, adv)
        step = -alpha * grad.sign() if target is not None else alpha * grad.sign()
        adv = torch.min(torch.max(adv.detach() + step, post - eps), post + eps).clamp(0, 1)
    return adv.detach()


def adversarial_block(model, pre_u8, post_u8, y, device, bs: int = 128, rows: np.ndarray | None = None) -> dict:
    out = {}
    torch.manual_seed(0)
    rows = np.arange(len(y)) if rows is None else rows
    dmg_idx = np.flatnonzero(y > 0)
    for kind, steps, target in (("fgsm", 1, None), ("pgd", 10, None), ("pgd_hide", 10, 0)):
        idx = dmg_idx if kind == "pgd_hide" else np.arange(len(y))
        out[kind] = {}
        for e in EPS:
            preds = []
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                pre, post = to_float(pre_u8[j], device), to_float(post_u8[j], device)
                yy = torch.from_numpy(y[j]).to(device)
                _set_rows(model, rows[j])
                adv = attack(model, pre, post, yy, e / 255, steps, target)
                with torch.no_grad():
                    preds.append(model(_norm(pre), _norm(adv)).argmax(1).cpu().numpy())
            pred = np.concatenate(preds)
            if kind == "pgd_hide":
                out[kind][str(e)] = {"hidden_share": float((pred == 0).mean()), "n_damaged": int(len(idx))}
            else:
                out[kind][str(e)] = score(y[idx], pred)
    return out


def run_one(run: Path, data_cache: dict, shards: str, device, bs: int, adv_n: int) -> dict:
    model, args = load_model(run, device)
    key = tuple(args["test_disasters"])
    if key not in data_cache:
        d = load_shards(shards, list(key))
        rng = np.random.default_rng(0)
        adv_idx = np.sort(rng.choice(len(d["y"]), size=min(adv_n, len(d["y"])), replace=False))
        data_cache.clear()  # keep only one setting in memory
        data_cache[key] = (d, adv_idx)
    d, adv_idx = data_cache[key]
    pre_u8, post_u8, y = d["X"][:, 0], d["X"][:, 1], d["y"]
    if args.get("context"):
        model = attach_context(model, run, d, device)

    res = {"run": str(run), "model": args["model"], "test_disasters": list(key), "n": int(len(y)),
           "context": bool(args.get("context"))}
    res["clean"] = score(y, predict_batches(model, pre_u8, post_u8, device, bs))
    res["colour_match"] = score(y, predict_batches(model, pre_u8, post_u8, device, bs,
                                                   transform=lambda pre, post, g: histogram_match(post, pre)))
    res["corruptions"] = {}
    for name, sevs in SEVERITIES.items():
        res["corruptions"][name] = []
        for k, s in enumerate(sevs):
            if name == "jpeg":  # deterministic, so recomputing it per model gives identical images
                pred = predict_batches(model, pre_u8, jpeg_uint8(post_u8, s), device, bs)
            else:
                pred = predict_batches(model, pre_u8, post_u8, device, bs,
                                       transform=lambda pre, post, g, n=name, s=s: corrupt(post, n, s, g),
                                       name=name, sev_idx=k)
            res["corruptions"][name].append({"severity": s, **score(y, pred)})
    if adv_n > 0:
        a = adv_idx
        res["adversarial_subset"] = {"n": int(len(a)), "clean": score(y[a], predict_batches(model, pre_u8[a], post_u8[a], device, bs, rows=a))}
        res["adversarial"] = adversarial_block(model, pre_u8[a], post_u8[a], y[a], device, rows=a)
    return res


def cmd_run(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # only finished runs: a run still training already has a best.pt but no results.json yet
    runs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat)
                   if (Path(p) / "best.pt").exists() and (Path(p) / "results.json").exists()})
    # group by setting so the test crops and their JPEG versions are prepared once per setting
    skipped = [r for r in runs if is_mask_run(r)]
    if skipped:  # e.g. "runs/*_michael_s?" also matches siamese_mask128_michael_s0
        print(f"skipping {len(skipped)} run(s) trained with --mask (not supported here yet):",
              ", ".join(r.name for r in skipped))
    runs = [r for r in runs if not is_mask_run(r)]
    keep = []
    for r in runs:
        why = check_crop_size(json.loads((r / "results.json").read_text()), args.shards)
        if why:
            print("skip", r.name, "-", why)
        else:
            keep.append(r)
    runs = keep
    runs.sort(key=lambda r: (tuple(json.loads((r / "results.json").read_text())["args"]["test_disasters"]), str(r)))
    cache: dict = {}
    for run in runs:
        out = run / "robustness.json"
        if out.exists() and not args.force:
            print("skip", run)
            continue
        print("scoring", run, flush=True)
        save_json(run_one(run, cache, args.shards, device, args.batch_size, args.adv_n), out)


# ----------------------------------------------------------------------------------------- report
def _stack(results: list[dict], getter) -> np.ndarray:
    return np.array([getter(r) for r in results], dtype=float)


def cmd_report(args) -> None:
    groups = {}
    for g in args.group:
        name, pat = g.split("=", 1)
        files = sorted(Path(p) / "robustness.json" for p in glob.glob(pat) if (Path(p) / "robustness.json").exists())
        if files:
            groups[name] = [json.loads(f.read_text()) for f in files]
    if not groups:
        raise SystemExit("no robustness.json files found")
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for name, rs in groups.items():
        s = {"n_seeds": len(rs), "clean": {}, "colour_match": {}, "corruptions": {}, "adversarial": {}}
        for k in ("macro_f1", "accuracy", "false_alarm_rate", "missed_damage_rate"):
            v = _stack(rs, lambda r: r["clean"][k])
            s["clean"][k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
            v = _stack(rs, lambda r: r["colour_match"][k])
            s["colour_match"][k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
        for c, sevs in SEVERITIES.items():
            m = np.array([[x["macro_f1"] for x in r["corruptions"][c]] for r in rs])
            fa = np.array([[x["false_alarm_rate"] for x in r["corruptions"][c]] for r in rs])
            md = np.array([[x["missed_damage_rate"] for x in r["corruptions"][c]] for r in rs])
            s["corruptions"][c] = {"severity": sevs, "macro_f1_mean": m.mean(0).tolist(), "macro_f1_std": m.std(0, ddof=1).tolist() if len(m) > 1 else [0.0] * len(sevs),
                                   "false_alarm_mean": fa.mean(0).tolist(), "missed_damage_mean": md.mean(0).tolist()}
        clean = np.mean([r["clean"]["macro_f1"] for r in rs])
        # one number per model: average relative drop in macro-F1 over all corruptions at severities 1-5
        drops = [1 - np.mean(s["corruptions"][c]["macro_f1_mean"]) / clean for c in SEVERITIES]
        s["mean_relative_drop"] = float(np.mean(drops))
        s["relative_drop_by_corruption"] = {c: float(d) for c, d in zip(SEVERITIES, drops)}
        if "adversarial" in rs[0]:
            for kind in ("fgsm", "pgd"):
                v = np.array([[r["adversarial"][kind][str(e)]["macro_f1"] for e in EPS] for r in rs])
                s["adversarial"][kind] = {"eps_255": EPS, "macro_f1_mean": v.mean(0).tolist(), "macro_f1_std": v.std(0, ddof=1).tolist() if len(v) > 1 else [0.0] * len(EPS)}
            v = np.array([[r["adversarial"]["pgd_hide"][str(e)]["hidden_share"] for e in EPS] for r in rs])
            s["adversarial"]["pgd_hide"] = {"eps_255": EPS, "hidden_share_mean": v.mean(0).tolist()}
            v = _stack(rs, lambda r: r["adversarial_subset"]["clean"]["macro_f1"])
            s["adversarial"]["clean_subset_macro_f1"] = float(v.mean())
            v = _stack(rs, lambda r: r["adversarial_subset"]["clean"]["missed_damage_rate"])
            s["adversarial"]["clean_subset_missed_damage"] = float(v.mean())
        summary[name] = s

    # corruption curves
    names = list(summary)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for ax, c in zip(axes.ravel(), SEVERITIES):
        for n in names:
            cs = summary[n]["corruptions"][c]
            x = [0] + list(range(1, 6))
            m = [summary[n]["clean"]["macro_f1"][0]] + cs["macro_f1_mean"]
            sd = [summary[n]["clean"]["macro_f1"][1]] + cs["macro_f1_std"]
            ax.plot(x, m, marker="o", ms=3, label=n)
            ax.fill_between(x, np.array(m) - sd, np.array(m) + sd, alpha=0.15)
        ax.set_title(PRETTY[c], fontsize=10)
        ax.set_xticks(range(6), ["clean", "1", "2", "3", "4", "5"])
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("test macro-F1")
    axes[1, 0].set_ylabel("test macro-F1")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Corrupting the post-disaster image, held-out {args.name} (mean ± sd over seeds)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"robustness_{args.name}_corruptions.png", dpi=150)
    plt.close(fig)

    # what kind of errors do corruptions cause? false alarms vs missed damage at severity 3
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    w = 0.8 / len(names)
    labels = ["clean"] + [PRETTY[c] for c in SEVERITIES]
    for i, n in enumerate(names):
        fa = [summary[n]["clean"]["false_alarm_rate"][0]] + [summary[n]["corruptions"][c]["false_alarm_mean"][2] for c in SEVERITIES]
        md = [summary[n]["clean"]["missed_damage_rate"][0]] + [summary[n]["corruptions"][c]["missed_damage_mean"][2] for c in SEVERITIES]
        xs = np.arange(len(labels)) + (i - (len(names) - 1) / 2) * w
        axes[0].bar(xs, fa, w, label=n)
        axes[1].bar(xs, md, w, label=n)
    for ax, t in zip(axes, ("False alarms: undamaged called damaged", "Missed damage: damaged called undamaged")):
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
        ax.set_title(t + " (severity 3)", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"robustness_{args.name}_error_types.png", dpi=150)
    plt.close(fig)

    if all(summary[n]["adversarial"] for n in names):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for n in names:
            a = summary[n]["adversarial"]
            for ax, kind in zip(axes[:2], ("fgsm", "pgd")):
                x = [0] + EPS
                m = [a["clean_subset_macro_f1"]] + a[kind]["macro_f1_mean"]
                ax.plot(range(len(x)), m, marker="o", ms=3, label=n)
            axes[2].plot(range(len(EPS) + 1), [a["clean_subset_missed_damage"]] + a["pgd_hide"]["hidden_share_mean"],
                         marker="o", ms=3, label=n)
        for ax, t in zip(axes, ("FGSM (untargeted)", "PGD-10 (untargeted)", "Targeted PGD: make damage disappear")):
            ax.set_xticks(range(len(EPS) + 1), ["0"] + [f"{e:g}" for e in EPS])
            ax.set_xlabel("epsilon (x/255 per pixel)")
            ax.set_title(t, fontsize=10)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("macro-F1")
        axes[1].set_ylabel("macro-F1")
        axes[2].set_ylabel("damaged buildings predicted no-damage")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Adversarial attacks on the post image, held-out {args.name}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"robustness_{args.name}_adversarial.png", dpi=150)
        plt.close(fig)

    if args.shards:
        example_figure(args.shards, groups[names[0]][0]["test_disasters"], fig_dir / f"robustness_{args.name}_examples.png")

    # markdown summary
    md = ["| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |",
          "|---|---|---|---|---|"]
    for n, s in summary.items():
        worst = max(s["relative_drop_by_corruption"], key=s["relative_drop_by_corruption"].get)
        md.append(f"| {n} | {s['clean']['macro_f1'][0]:.3f} ± {s['clean']['macro_f1'][1]:.3f} | "
                  f"{s['colour_match']['macro_f1'][0]:.3f} ± {s['colour_match']['macro_f1'][1]:.3f} | "
                  f"{100 * s['mean_relative_drop']:.1f}% | {PRETTY[worst]} ({100 * s['relative_drop_by_corruption'][worst]:.1f}%) |")
    md += ["", "| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |",
           "|---|---|---|---|---|"]
    for n, s in summary.items():
        md.append(f"| {n} | {s['clean']['false_alarm_rate'][0]:.3f} | {s['colour_match']['false_alarm_rate'][0]:.3f} | "
                  f"{s['clean']['missed_damage_rate'][0]:.3f} | {s['colour_match']['missed_damage_rate'][0]:.3f} |")
    if all(summary[n]["adversarial"] for n in names):
        md += ["", "| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |",
               "|---|---|---|---|---|---|---|"]
        for n, s in summary.items():
            a = s["adversarial"]
            md.append(f"| {n} | {a['clean_subset_macro_f1']:.3f} | {a['fgsm']['macro_f1_mean'][1]:.3f} | {a['fgsm']['macro_f1_mean'][3]:.3f} | "
                      f"{a['pgd']['macro_f1_mean'][1]:.3f} | {a['pgd']['macro_f1_mean'][3]:.3f} | {100 * a['pgd_hide']['hidden_share_mean'][2]:.1f}% |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(summary, out.with_suffix(".json"))
    print("\n".join(md))


def example_figure(shards: str, disasters: list[str], path: Path) -> None:
    """One damaged test building with every corruption at severity 3, for the report."""
    d = load_shards(shards, disasters)
    cand = np.flatnonzero((d["y"] == 3) & (d["area"] > np.quantile(d["area"], 0.6)))
    i = int(cand[0]) if len(cand) else 0
    dev = torch.device("cpu")
    post = to_float(d["X"][i:i + 1, 1], dev)
    pre = to_float(d["X"][i:i + 1, 0], dev)
    panels = [("pre (unchanged)", pre), ("post (clean)", post)]
    for name, sevs in SEVERITIES.items():
        if name == "jpeg":
            img = to_float(jpeg_uint8(d["X"][i:i + 1, 1], sevs[2]), dev)
        else:
            img = corrupt(post, name, sevs[2], _gen(name, 2, 0, dev))
        panels.append((f"{PRETTY[name]}", img))
    panels.append(("colour-matched to pre", histogram_match(post, pre)))
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8))
    for ax, (t, img) in zip(axes.ravel(), panels):
        ax.imshow(img[0].permute(1, 2, 0).numpy())
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"What the corruptions look like (severity 3 of 5), a destroyed building from {d['disaster'][i]}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--runs", nargs="+", required=True, help="run dirs or globs")
    r.add_argument("--shards", default="data/crops")
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument("--adv-n", type=int, default=2000, help="test buildings used for the adversarial attacks (0 = skip)")
    r.add_argument("--force", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--name", required=True)
    p.add_argument("--group", nargs="+", required=True, help="model=glob of run dirs")
    p.add_argument("--shards", default=None, help="crop shards, for the example figure")
    p.add_argument("--out", required=True)
    p.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    main()
