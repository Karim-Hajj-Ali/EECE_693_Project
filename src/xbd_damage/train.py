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
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .metrics import per_group, summarize
from .models import BACKBONES, MODEL_NAMES, build_model, count_flops, count_params, to_probs
from .utils import save_json, seed_everything, tqdm


def make_criterion(args, w: torch.Tensor):
    """CE (default), class-weighted focal loss, or the ordinal binary loss; all use the class weights w.

    Weighted losses are normalised by the sum of the weights in the batch, as nn.CrossEntropyLoss(weight=)
    does, so the loss scale stays comparable.
    """
    if args.ordinal:
        if args.loss != "ce":
            raise SystemExit("--ordinal uses its own binary loss; combine it with --loss ce")
        k = torch.arange(3, device=w.device)

        def ordinal_loss(logits, y):
            t = (y[:, None] > k[None]).float()
            per = F.binary_cross_entropy_with_logits(logits.float(), t, reduction="none").sum(1)
            wy = w[y]
            return (wy * per).sum() / wy.sum()
        return ordinal_loss
    if args.loss == "focal":
        g = args.focal_gamma

        def focal(logits, y):
            logp = F.log_softmax(logits.float(), dim=1).gather(1, y[:, None]).squeeze(1)
            wy = w[y]
            return (wy * (1 - logp.exp()).pow(g) * -logp).sum() / wy.sum()
        return focal
    return nn.CrossEntropyLoss(weight=w)


def code_info() -> dict:
    """Which code this run used: git commit, whether tracked files differ from it, and a hash of the
    package source (line endings normalised, so a Windows checkout hashes like a Linux one)."""
    import hashlib
    import shutil

    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for f in sorted((root / "src" / "xbd_damage").glob("*.py")):
        h.update(f.name.encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    info = {"src_sha256": h.hexdigest(), "git_commit": None, "git_dirty": None}
    git = shutil.which("git") or next((g for g in (r"C:\Program Files\Git\cmd\git.exe",) if Path(g).exists()), None)
    if git and (root / ".git").exists():
        try:
            r = subprocess.run([git, "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
            info["git_commit"] = r.stdout.strip() or None
            d = subprocess.run([git, "-C", str(root), "status", "--porcelain", "--untracked-files=no", "--", "src"],
                               capture_output=True, text=True, timeout=20)
            info["git_dirty"] = bool(d.stdout.strip())
        except Exception as e:  # never fail a run over this
            info["git_error"] = str(e)
    return info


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


class GpuMonitor:
    """Samples GPU utilisation with nvidia-smi every few seconds in a background thread.

    Used to check that training keeps the GPU busy instead of waiting for data. Silently does
    nothing when nvidia-smi is not available.
    """

    def __init__(self, every: float = 5.0):
        self.samples: list[tuple[float, float]] = []
        self.every = every
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10)
                self.samples.append((time.time(), float(r.stdout.strip().splitlines()[0])))
            except Exception:
                return
            self._stop.wait(self.every)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()

    def mean_between(self, t0: float, t1: float) -> float | None:
        v = [u for t, u in self.samples if t0 <= t <= t1]
        return float(np.mean(v)) if v else None


@torch.no_grad()
def swa_update(avg: dict | None, n: int, model) -> tuple[dict, int]:
    """Running mean of the model's floating-point weights (float32 on the CPU); BN buffers are recomputed later."""
    sd = model.state_dict()
    if avg is None:
        avg = {k: v.detach().float().cpu().clone() for k, v in sd.items() if v.is_floating_point()}
        return avg, 1
    n += 1
    for k in avg:
        avg[k] += (sd[k].detach().float().cpu() - avg[k]) / n
    return avg, n


@torch.no_grad()
def swa_apply(model, avg: dict) -> None:
    sd = model.state_dict()
    for k, v in avg.items():
        sd[k].copy_(v.to(sd[k].dtype))


@torch.no_grad()
def recompute_bn(model, loader, device, use_amp: bool) -> int:
    """Re-estimate every batch-norm mean / variance on ``loader`` (training data, no augmentation).

    Averaged weights do not match the running statistics of any single epoch, so after SWA the BN
    statistics have to be recomputed (Izmailov et al. 2018). Cumulative average (momentum=None) over
    one pass. Returns the number of batches used.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return 0
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.eval()
    for m in bns:
        m.train()
    nb = 0
    for *xs, _ in loader:
        if xs[0].shape[0] < 8:  # a tiny last batch only adds noise
            continue
        with torch.autocast(device_type=device.type, enabled=use_amp):
            model(*(x.to(device) for x in xs))
        nb += 1
    for m in bns:
        m.momentum = 0.1
    model.eval()
    return nb


@torch.no_grad()
def predict(model, loader, device):
    """Works for image-only batches (pre, post, y) and context batches (pre, post, ctx, y)."""
    model.eval()
    probs, ys = [], []
    for *xs, y in loader:
        logits = model(*(x.to(device) for x in xs))
        probs.append(to_probs(model, logits).cpu().numpy())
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
    ap.add_argument("--loss", choices=["ce", "focal"], default="ce",
                    help="focal: class-weighted focal loss (Lin et al. 2017) with --focal-gamma")
    ap.add_argument("--focal-gamma", type=float, default=2.0)
    ap.add_argument("--ordinal", action="store_true",
                    help="3 ordinal outputs P(damage > k), binary cross-entropy with the class weights; "
                         "class probabilities from the cumulative ones (models.ordinal_probs)")
    ap.add_argument("--init-from", default=None,
                    help="start from these weights (a best.pt of the same configuration), e.g. to fine-tune a "
                         "disaster-type expert from the generalist (TECHNICAL_NOTES 31.17)")
    ap.add_argument("--two-view", type=float, default=None,
                    help="add a second, centred view keeping this fraction of the crop (0.8 on 1.5x crops = 1.2x "
                         "window); both views share the encoder, features concatenated (TECHNICAL_NOTES 31.16)")
    ap.add_argument("--clahe", action="store_true",
                    help="CLAHE on the Lab lightness of every crop (clip 2.0, 4x4 tiles), all splits (fast loader)")
    ap.add_argument("--photometric", type=float, default=0.0,
                    help="mild brightness/contrast jitter of this strength (e.g. 0.1), independent for pre and "
                         "post, training batches only (fast loader)")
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
    ap.add_argument("--diag-tile-val", action="store_true",
                    help="with --val-disasters: keep the usual val tiles out of training as a second validation "
                         "that is only RECORDED (never used to choose); also saves best_tiles.pt and scores it "
                         "on test at the end, to compare the two ways of choosing the epoch")
    ap.add_argument("--select-last", action="store_true",
                    help="no checkpoint selection: keep the last epoch (final refit on all training disasters "
                         "with an epoch count chosen beforehand on the validation disaster)")
    ap.add_argument("--loader", choices=["fast", "torch"], default="fast",
                    help="fast: whole batches from memory, augmentation on the GPU (default); torch: DataLoader. "
                         "Context runs always use the DataLoader")
    ap.add_argument("--mmap-dir", default=None,
                    help="memory-map the crops through .npy files in this folder (machines with little RAM)")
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
    ap.add_argument("--swa-last", type=int, default=0,
                    help="fixed-epoch rule (TECHNICAL_NOTES Section 30): average the weights of the last K epochs, "
                         "recompute BN on the training data (no augmentation) and use that model. No per-epoch "
                         "selection; validation is only recorded")
    ap.add_argument("--context-noperim", action="store_true",
                    help="hazard context: treat the wildfire perimeters as missing (they are close to a label "
                         "proxy for the fires); terrain features stay")
    ap.add_argument("--context-mask", nargs="*", default=None,
                    help="disasters whose context is treated as missing (time-rule check, e.g. hurricane-matthew)")
    args = ap.parse_args()

    seed_everything(args.seed)
    code = code_info()
    print("code:", code)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    # all inputs have the same size, so let cuDNN pick its fastest convolution kernels once
    torch.backends.cudnn.benchmark = True

    ctx_cfg = None
    if args.context:
        ctx_cfg = {"path": args.context, "features": args.context_features, "dropout": args.context_dropout,
                   "mask_disasters": args.context_mask, "noperim": args.context_noperim}
    ds = make_datasets(args.shards, args.test_disasters, args.val_frac, args.seed,
                       exclude_train=args.exclude_train, random_split=args.random_split,
                       label_noise=args.label_noise, train_frac=args.train_frac, context=ctx_cfg,
                       val_disasters=args.val_disasters, use_mask=args.mask,
                       diag_tile_val=args.diag_tile_val, mmap_dir=args.mmap_dir)
    context_stats = ds.pop("context_stats", None)
    split_info = ds.pop("split_info")
    for s, info in split_info.items():
        print(f"{s:9s} n={info['n']:6d} classes={info['class_counts']} disasters={sorted(info['disasters'])}")
    if context_stats:
        print("context:", context_stats)
    if args.label_noise > 0:
        changed = float((ds["train"].y != ds["train"].y_clean).mean())
        print(f"label noise: {changed:.3%} of training labels moved one level")
    if len(ds["train"]) == 0 or len(ds["test"]) == 0:
        raise SystemExit("empty train or test split - check --test-disasters against the shard names")
    use_fast = args.loader == "fast" and not args.context
    if use_fast:
        from .batches import FastBatches

        mk = lambda d, shuffle: FastBatches(d, args.batch_size, shuffle, device, clahe=args.clahe,
                                            photometric=args.photometric if shuffle else 0.0)
    else:
        mk = lambda d, shuffle: DataLoader(d, batch_size=args.batch_size, shuffle=shuffle,
                                           num_workers=args.workers, pin_memory=device.type == "cuda")
    loaders = {s: mk(d, s == "train") for s, d in ds.items()}
    has_tiles = "val_tiles" in ds and len(ds["val_tiles"]) > 0

    counts = np.bincount(ds["train"].y, minlength=4).astype(float)
    if args.class_weights == "none":
        w = np.ones(4)
    else:
        w = (1.0 / np.maximum(counts, 1)) ** (0.5 if args.class_weights == "sqrt" else 1.0)
        w = w / w.sum() * 4
    print("train class counts:", counts.astype(int).tolist(), "loss weights:", np.round(w, 2).tolist())
    if (args.photometric or args.clahe) and not use_fast:
        raise SystemExit("--photometric / --clahe need the fast loader (no --context, --loader fast)")
    criterion = make_criterion(args, torch.tensor(w, dtype=torch.float32, device=device))

    n_out = 3 if args.ordinal else 4
    views = (1.0, args.two_view) if args.two_view else (1.0,)
    if args.two_view and args.context:
        raise SystemExit("--two-view is not implemented with --context")
    if args.context:
        from .fusion import ContextFusion

        model = ContextFusion(args.model, ds["train"].ctx.shape[1], not args.no_pretrained, n_out, args.upsample,
                              backbone=args.backbone, mask=args.mask).to(device)
    else:
        model = build_model(args.model, not args.no_pretrained, n_out, args.upsample, args.backbone,
                            mask=args.mask, views=views).to(device)
    model.ordinal = args.ordinal
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device))
        print("initialised from", args.init_from)
    print(f"{args.model}: {count_params(model) / 1e6:.2f}M params, crops {ds['train'].side} px"
          + (", footprint mask channel" if args.mask else ""))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    if args.swa_last and not (1 <= args.swa_last <= args.epochs):
        raise SystemExit("--swa-last must be between 1 and --epochs")
    swa_from = args.epochs - args.swa_last + 1 if args.swa_last else None
    swa_avg, swa_n = None, 0

    log_path = out / "train_log.csv"
    best, best_path = -1.0, out / "best.pt"
    best_tiles, best_tiles_path = -1.0, out / "best_tiles.pt"
    best_epoch, best_epoch_tiles = 0, 0
    history: list[dict] = []
    last_path = out / "last.pt"
    train_time = 0.0
    start_epoch = 1
    # best.pt is written before last.pt in every epoch, so a usable last.pt always has a best.pt
    ck = try_resume(last_path, model, opt, sched, scaler) if args.resume and best_path.exists() else None
    if ck is not None:
        start_epoch, best, train_time = ck["epoch"] + 1, ck["best"], ck["train_time"]
        best_tiles, best_epoch = ck.get("best_tiles", -1.0), ck.get("best_epoch", 0)
        best_epoch_tiles, history = ck.get("best_epoch_tiles", 0), ck.get("history", [])
        swa_avg, swa_n = ck.get("swa_avg"), ck.get("swa_n", 0)
        print(f"resuming after epoch {ck['epoch']} (best val macro-F1 so far {best:.4f})")
    else:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_macro_f1", "val_damage_f1", "val_acc", "seconds",
                                    "val_tiles_macro_f1", "gpu_util", "data_wait_share"])
    gpu = GpuMonitor().start() if device.type == "cuda" else None
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, losses, wait = time.time(), [], 0.0
        it = iter(tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False))
        step = 0
        while True:
            if args.max_steps and step >= args.max_steps:
                break
            tw = time.time()
            try:
                *xs, y = next(it)
            except StopIteration:
                break
            wait += time.time() - tw
            step += 1
            xs, y = [x.to(device) for x in xs], y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(*xs), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        getattr(it, "close", lambda: None)()  # stops the batch thread when --max-steps ended the epoch early
        sched.step()
        t_train = time.time()
        train_time += t_train - t0
        util = gpu.mean_between(t0, t_train) if gpu else None
        wait_share = wait / max(t_train - t0, 1e-9)

        if len(ds["val"]):
            p, yv = predict(model, loaders["val"], device)
            vm = summarize(yv, p.argmax(1))
        else:
            vm = {"macro_f1": 0.0, "damage_f1": 0.0, "accuracy": 0.0}
        vt = None
        if has_tiles:  # recorded only, never used to choose
            p, yt = predict(model, loaders["val_tiles"], device)
            vt = summarize(yt, p.argmax(1))
        print(f"epoch {epoch}: loss={np.mean(losses):.4f} val macro-F1={vm['macro_f1']:.3f} "
              f"damage-F1={vm['damage_f1']:.3f} acc={vm['accuracy']:.3f}"
              + (f" | tile-val macro-F1={vt['macro_f1']:.3f}" if vt else "")
              + (f" | GPU {util:.0f}%" if util is not None else "") + f" | waiting for data {wait_share:.0%}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{np.mean(losses):.5f}", f"{vm['macro_f1']:.4f}",
                                    f"{vm['damage_f1']:.4f}", f"{vm['accuracy']:.4f}", f"{time.time() - t0:.1f}",
                                    f"{vt['macro_f1']:.4f}" if vt else "", f"{util:.0f}" if util is not None else "",
                                    f"{wait_share:.3f}"])
        history.append({"epoch": epoch, "val_macro_f1": vm["macro_f1"],
                        "val_tiles_macro_f1": vt["macro_f1"] if vt else None,
                        "gpu_util": util, "data_wait_share": wait_share, "train_seconds": t_train - t0})
        if args.select_last or vm["macro_f1"] >= best:
            best, best_epoch = vm["macro_f1"], epoch
            atomic_save(model.state_dict(), best_path)
        if vt and vt["macro_f1"] >= best_tiles:
            best_tiles, best_epoch_tiles = vt["macro_f1"], epoch
            atomic_save(model.state_dict(), best_tiles_path)
        if swa_from and epoch >= swa_from:
            swa_avg, swa_n = swa_update(swa_avg, swa_n, model)
        if args.resume:
            atomic_save({"epoch": epoch, "swa_avg": swa_avg, "swa_n": swa_n, "best": best, "best_tiles": best_tiles, "best_epoch": best_epoch,
                         "best_epoch_tiles": best_epoch_tiles, "history": history,
                         "train_time": train_time, "model": model.state_dict(),
                         "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                         "rng_torch": torch.get_rng_state(), "rng_np": np.random.get_state(),
                         "rng_py": random.getstate(),
                         "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                        last_path)
        if os.environ.get("XBD_CRASH_AFTER_EPOCH") == str(epoch):  # tests only: simulate a crash
            os._exit(3)

    if gpu:
        gpu.stop()
    swa_info = None
    if swa_from:
        if swa_n != args.swa_last:
            raise RuntimeError(f"SWA averaged {swa_n} epochs, expected {args.swa_last}")
        # diagnostic only: the test score had the Matthew/validation curve picked the epoch (old rule)
        sel_epoch = best_epoch
        try:  # a crash (blue screen) right after a save can leave best.pt unreadable; the diagnostic is optional
            model.load_state_dict(torch.load(best_path, map_location=device))
            p_sel, y_sel = predict(model, loaders["test"], device)
            diag_val_selected = summarize(y_sel, p_sel.argmax(1))
        except Exception as e:
            print("diagnostic (val-selected epoch) skipped:", e)
            diag_val_selected, sel_epoch = None, None
        swa_apply(model, swa_avg)
        if use_fast:
            bn_loader = FastBatches(ds["train"], args.batch_size, False, device, augment=False, clahe=args.clahe)
        else:
            import copy

            plain = copy.copy(ds["train"])
            plain.augment = False  # also switches the context dropout off
            bn_loader = DataLoader(plain, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        nb = recompute_bn(model, bn_loader, device, use_amp)
        atomic_save(model.state_dict(), best_path)
        swa_val = summarize(*(lambda pr: (pr[1], pr[0].argmax(1)))(predict(model, loaders["val"], device))) \
            if len(ds["val"]) else None
        best = swa_val["macro_f1"] if swa_val else 0.0
        best_epoch = f"swa {swa_from}-{args.epochs}"
        swa_info = {"epochs": list(range(swa_from, args.epochs + 1)), "bn_batches": nb,
                    "test_if_val_selected_epoch_DIAGNOSTIC": diag_val_selected,
                    "val_selected_epoch_DIAGNOSTIC": sel_epoch}
    model.load_state_dict(torch.load(best_path, map_location=device))
    results = {"args": vars(args), "params_millions": count_params(model) / 1e6,
               "train_seconds": train_time, "best_val_macro_f1": best, "crop_size": ds["train"].side,
               "best_epoch": best_epoch, "selection": (f"SWA of epochs {swa_from}-{args.epochs}, BN recomputed on train"
                                                        if swa_from else "last epoch" if args.select_last else
               ("val disasters: " + ", ".join(args.val_disasters) if args.val_disasters else "val tiles")),
               "swa": swa_info, "code": code,
               "split_info": split_info, "class_weights": [float(v) for v in w], "epochs_log": history}
    utils = [h["gpu_util"] for h in history if h.get("gpu_util") is not None]
    if utils:
        results["gpu_util_mean"] = float(np.mean(utils))
    results["data_wait_share_mean"] = float(np.mean([h["data_wait_share"] for h in history])) if history else None
    if has_tiles:
        results["best_val_tiles_macro_f1"] = best_tiles
        results["best_epoch_tiles"] = best_epoch_tiles
    if context_stats:
        results["context_stats"] = context_stats
    if not args.context:
        try:
            results["gflops_per_building"] = count_flops(model, side=ds["train"].side)
        except Exception as e:  # FLOP counting is a nice-to-have, never fail a run over it
            print("flop count skipped:", e)
    for split in ("val", "val_tiles", "test"):
        if split not in ds or len(ds[split]) == 0:
            continue
        probs, y = predict(model, loaders[split], device)
        pred = probs.argmax(1)
        results[split] = summarize(y, pred)
        if split == "val":
            np.savez_compressed(out / "val_predictions.npz", probs=probs, y=y, uid=ds["val"].uid,
                                tile_id=ds["val"].tile_id)
        if split == "test":
            results["test_per_disaster"] = per_group(y, pred, ds["test"].disaster)
            np.savez_compressed(out / "test_predictions.npz", probs=probs, y=y,
                                disaster=ds["test"].disaster, tile_id=ds["test"].tile_id,
                                uid=ds["test"].uid, area=ds["test"].area)
        s = results[split]
        print(f"[{split}] n={s['n']} macro-F1={s['macro_f1']:.3f} damage-F1={s['damage_f1']:.3f} "
              f"acc={s['accuracy']:.3f} ordinal-MAE={s['ordinal_mae']:.3f}")

    if has_tiles and not args.context:
        # diagnostic only: what the test score would have been had the tile validation chosen the epoch
        diag = build_model(args.model, False, n_out, args.upsample, args.backbone, mask=args.mask,
                           views=views).to(device)
        diag.ordinal = args.ordinal  # same head as the trained model (3 cumulative logits for C6)
        diag.load_state_dict(torch.load(best_tiles_path, map_location=device))
        probs, y = predict(diag, loaders["test"], device)
        results["test_tile_selected"] = summarize(y, probs.argmax(1))
        np.savez_compressed(out / "test_predictions_tile_selected.npz", probs=probs, y=y,
                            tile_id=ds["test"].tile_id, uid=ds["test"].uid)
        s = results["test_tile_selected"]
        print(f"[test, epoch chosen by tile-val (diagnostic)] epoch {best_epoch_tiles}: macro-F1={s['macro_f1']:.3f}")
        del diag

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
