"""Train a damage classifier on seen disasters and test it on UNSEEN disasters.

Usage:
    python -m xbd_damage.train --shards data/crops --model siamese \
        --test-disasters hurricane-michael --epochs 10 --out runs/siamese
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .metrics import per_group, summarize
from .models import BACKBONES, MODEL_NAMES, build_model, count_flops, count_params
from .utils import save_json, seed_everything, tqdm


def atomic_save(obj, path: Path) -> None:
    """Write to <path>.tmp and rename, so a disconnect mid-write never leaves a broken checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def try_resume(last_path: Path, model, opt, sched, scaler):
    """State saved by the previous attempt of this run (--resume), or None to start from epoch 1."""
    if not last_path.exists():
        return None
    try:
        # on the CPU: the RNG states must stay CPU tensors; the optimiser moves its own state to the GPU
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
    except Exception as e:  # a half-written file: start over rather than crash the queue
        print(f"could not read {last_path} ({e}); starting from epoch 1")
        return None
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    torch.set_rng_state(ck["rng_torch"])
    np.random.set_state(ck["rng_np"])
    random.setstate(ck["rng_py"])
    if torch.cuda.is_available() and ck.get("rng_cuda") is not None:
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return ck


@torch.no_grad()
def predict(model, loader, device):
    """Works for image-only batches (pre, post, y) and context batches (pre, post, ctx, y)."""
    model.eval()
    probs, ys = [], []
    for *xs, y in loader:
        logits = model(*(x.to(device) for x in xs))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--model", choices=MODEL_NAMES, default="siamese")
    ap.add_argument("--backbone", choices=BACKBONES, default="resnet18")
    ap.add_argument("--test-disasters", nargs="+", required=True, help="disasters never seen in training")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--upsample", type=int, default=None, help="resize crops to this side before the CNN (e.g. 128)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--class-weights", choices=["none", "sqrt", "inverse"], default="sqrt")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=None, help="stop each epoch early (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--label-noise", type=float, default=0.0,
                    help="share of train/val labels moved one damage level (robustness to imperfect labels)")
    ap.add_argument("--exclude-train", nargs="*", default=None,
                    help="disasters removed from train/val (e.g. the floods, to test the major-damage hypothesis)")
    ap.add_argument("--random-split", type=float, default=None,
                    help="share of random tiles from ALL disasters used as test (ignores --test-disasters)")
    ap.add_argument("--val-disasters", nargs="*", default=None,
                    help="validate on these whole disasters (left out of training) instead of random tiles")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="use only this share of the training tiles (learning curve)")
    ap.add_argument("--context", default=None,
                    help="context CSV from xbd_damage.ghsl (multimodal late fusion); omit for image-only")
    ap.add_argument("--context-features", choices=["log", "rank", "generic", "generic_type"], default="log",
                    help="log/rank: GHSL population; generic(_type): f_ (and t_) columns from xbd_damage.hazard")
    ap.add_argument("--context-dropout", type=float, default=0.3, help="modality dropout rate during training")
    ap.add_argument("--resume", action="store_true",
                    help="save last.pt after every epoch and continue from it if it exists (Colab disconnects)")
    ap.add_argument("--mask", action="store_true",
                    help="add the building's footprint as a 4th input channel (shards from crops.py --mask)")
    ap.add_argument("--context-mask", nargs="*", default=None,
                    help="disasters whose context is treated as missing (time-rule check, e.g. hurricane-matthew)")
    args = ap.parse_args()

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    # all inputs have the same size, so let cuDNN pick its fastest convolution kernels once
    torch.backends.cudnn.benchmark = True

    ctx_cfg = None
    if args.context:
        ctx_cfg = {"path": args.context, "features": args.context_features, "dropout": args.context_dropout,
                   "mask_disasters": args.context_mask}
    ds = make_datasets(args.shards, args.test_disasters, args.val_frac, args.seed,
                       exclude_train=args.exclude_train, random_split=args.random_split,
                       label_noise=args.label_noise, train_frac=args.train_frac, context=ctx_cfg,
                       val_disasters=args.val_disasters, use_mask=args.mask)
    context_stats = ds.pop("context_stats", None)
    print({k: len(v) for k, v in ds.items()})
    if context_stats:
        print("context:", context_stats)
    if args.label_noise > 0:
        changed = float((ds["train"].y != ds["train"].y_clean).mean())
        print(f"label noise: {changed:.3%} of training labels moved one level")
    if len(ds["train"]) == 0 or len(ds["test"]) == 0:
        raise SystemExit("empty train or test split - check --test-disasters against the shard names")
    mk = lambda d, shuffle: DataLoader(d, batch_size=args.batch_size, shuffle=shuffle,
                                       num_workers=args.workers, pin_memory=device.type == "cuda")
    loaders = {"train": mk(ds["train"], True), "val": mk(ds["val"], False), "test": mk(ds["test"], False)}

    counts = np.bincount(ds["train"].y, minlength=4).astype(float)
    if args.class_weights == "none":
        w = np.ones(4)
    else:
        w = (1.0 / np.maximum(counts, 1)) ** (0.5 if args.class_weights == "sqrt" else 1.0)
        w = w / w.sum() * 4
    print("train class counts:", counts.astype(int).tolist(), "loss weights:", np.round(w, 2).tolist())
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device))

    if args.context:
        from .fusion import ContextFusion

        model = ContextFusion(args.model, ds["train"].ctx.shape[1], not args.no_pretrained, 4, args.upsample,
                              backbone=args.backbone, mask=args.mask).to(device)
    else:
        model = build_model(args.model, not args.no_pretrained, 4, args.upsample, args.backbone,
                            mask=args.mask).to(device)
    print(f"{args.model}: {count_params(model) / 1e6:.2f}M params, crops {ds['train'].side} px"
          + (", footprint mask channel" if args.mask else ""))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    log_path = out / "train_log.csv"
    best, best_path = -1.0, out / "best.pt"
    last_path = out / "last.pt"
    train_time = 0.0
    start_epoch = 1
    # best.pt is written before last.pt in every epoch, so a usable last.pt always has a best.pt
    ck = try_resume(last_path, model, opt, sched, scaler) if args.resume and best_path.exists() else None
    if ck is not None:
        start_epoch, best, train_time = ck["epoch"] + 1, ck["best"], ck["train_time"]
        print(f"resuming after epoch {ck['epoch']} (best val macro-F1 so far {best:.4f})")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1", "val_damage_f1", "val_acc", "seconds"])
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for step, (*xs, y) in enumerate(tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False)):
            if args.max_steps and step >= args.max_steps:
                break
            xs, y = [x.to(device) for x in xs], y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(*xs), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        train_time += time.time() - t0

        if len(ds["val"]):
            p, yv = predict(model, loaders["val"], device)
            vm = summarize(yv, p.argmax(1))
        else:
            vm = {"macro_f1": 0.0, "damage_f1": 0.0, "accuracy": 0.0}
        print(f"epoch {epoch}: loss={np.mean(losses):.4f} val macro-F1={vm['macro_f1']:.3f} "
              f"damage-F1={vm['damage_f1']:.3f} acc={vm['accuracy']:.3f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{np.mean(losses):.5f}", f"{vm['macro_f1']:.4f}",
                                    f"{vm['damage_f1']:.4f}", f"{vm['accuracy']:.4f}", f"{time.time() - t0:.1f}"])
        if vm["macro_f1"] >= best:
            best = vm["macro_f1"]
            atomic_save(model.state_dict(), best_path)
        if args.resume:
            atomic_save({"epoch": epoch, "best": best, "train_time": train_time, "model": model.state_dict(),
                         "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                         "rng_torch": torch.get_rng_state(), "rng_np": np.random.get_state(),
                         "rng_py": random.getstate(),
                         "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                        last_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    results = {"args": vars(args), "params_millions": count_params(model) / 1e6,
               "train_seconds": train_time, "best_val_macro_f1": best, "crop_size": ds["train"].side}
    if context_stats:
        results["context_stats"] = context_stats
    if not args.context:
        try:
            results["gflops_per_building"] = count_flops(model, side=ds["train"].side)
        except Exception as e:  # FLOP counting is a nice-to-have, never fail a run over it
            print("flop count skipped:", e)
    for split in ("val", "test"):
        if len(ds[split]) == 0:
            continue
        probs, y = predict(model, loaders[split], device)
        pred = probs.argmax(1)
        results[split] = summarize(y, pred)
        if split == "test":
            results["test_per_disaster"] = per_group(y, pred, ds["test"].disaster)
            np.savez_compressed(out / "test_predictions.npz", probs=probs, y=y,
                                disaster=ds["test"].disaster, tile_id=ds["test"].tile_id,
                                uid=ds["test"].uid, area=ds["test"].area)
        s = results[split]
        print(f"[{split}] n={s['n']} macro-F1={s['macro_f1']:.3f} damage-F1={s['damage_f1']:.3f} "
              f"acc={s['accuracy']:.3f} ordinal-MAE={s['ordinal_mae']:.3f}")

    # rough inference latency (batch of 1, 20 runs)
    model.eval()
    *xs, _ = ds["test"][0]
    xs = [x[None].to(device) for x in xs]
    with torch.no_grad():
        for _ in range(3):
            model(*xs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            model(*xs)
        if device.type == "cuda":
            torch.cuda.synchronize()
    results["latency_ms_per_building"] = (time.time() - t0) / 20 * 1000
    save_json(results, out / "results.json")
    last_path.unlink(missing_ok=True)  # only needed while training; ~130 MB per run on Drive
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
