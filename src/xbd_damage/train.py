"""Train a damage classifier on seen disasters and test it on UNSEEN disasters.

Usage:
    python -m xbd_damage.train --shards data/crops --model siamese \
        --test-disasters hurricane-michael --epochs 10 --out runs/siamese
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .metrics import per_group, summarize
from .models import MODEL_NAMES, build_model, count_params
from .utils import save_json, seed_everything, tqdm


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for pre, post, y in loader:
        logits = model(pre.to(device), post.to(device))
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--model", choices=MODEL_NAMES, default="siamese")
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
    args = ap.parse_args()

    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ds = make_datasets(args.shards, args.test_disasters, args.val_frac, args.seed)
    print({k: len(v) for k, v in ds.items()})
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

    model = build_model(args.model, not args.no_pretrained, 4, args.upsample).to(device)
    print(f"{args.model}: {count_params(model) / 1e6:.2f}M params")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    log_path = out / "train_log.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1", "val_damage_f1", "val_acc", "seconds"])

    best, best_path = -1.0, out / "best.pt"
    train_time = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for step, (pre, post, y) in enumerate(tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False)):
            if args.max_steps and step >= args.max_steps:
                break
            pre, post, y = pre.to(device), post.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(pre, post), y)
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
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=device))
    results = {"args": vars(args), "params_millions": count_params(model) / 1e6,
               "train_seconds": train_time, "best_val_macro_f1": best}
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
    pre, post, _ = ds["test"][0]
    pre, post = pre[None].to(device), post[None].to(device)
    with torch.no_grad():
        for _ in range(3):
            model(pre, post)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            model(pre, post)
        if device.type == "cuda":
            torch.cuda.synchronize()
    results["latency_ms_per_building"] = (time.time() - t0) / 20 * 1000
    save_json(results, out / "results.json")
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
