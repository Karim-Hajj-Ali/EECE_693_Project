"""Efficiency benchmark of the deep models, measured the same way for every model in one process.

Per model: parameters, checkpoint size, wall time of one full training epoch (same data, batch size,
AMP and optimiser as train.py, no validation), peak GPU memory while training and for one inference
batch, batch-1 latency on GPU and CPU (median of repeated runs), and wall time to score the whole test
set including data loading. On a GPU it also samples the board power with nvidia-smi during the
training epoch and the test-set pass, so we get the energy in joules (mean watts x seconds). That is
the whole board, not just our process, so nothing else should run on the GPU during the benchmark.

Usage:
    python -m xbd_damage.efficiency --shards data/crops --test-disasters hurricane-michael \
        --runs post_only=runs/post_only early=runs/early siamese=runs/siamese --out reports/efficiency
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .models import build_model, count_flops, count_params
from .utils import save_json, seed_everything


class PowerMeter:
    """Reads the GPU board power (watts) with nvidia-smi in a background thread while the block runs."""

    def __init__(self, interval: float = 0.25):
        self.interval, self.samples, self._stop = interval, [], threading.Event()
        self.enabled = shutil.which("nvidia-smi") is not None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                self.samples.append(float(out.strip().splitlines()[0]))
            except Exception:  # a missed sample is fine, the mean uses the rest
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self.t0 = time.perf_counter()
        if self.enabled:
            self._th = threading.Thread(target=self._run, daemon=True)
            self._th.start()
        return self

    def __exit__(self, *exc) -> None:
        self.seconds = time.perf_counter() - self.t0
        if self.enabled:
            self._stop.set()
            self._th.join()

    def result(self) -> dict:
        w = float(np.mean(self.samples)) if self.samples else float("nan")
        return {"mean_watts": w, "seconds": self.seconds, "joules": w * self.seconds, "samples": len(self.samples)}


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def time_runs(fn, n: int, warmup: int, device: torch.device) -> dict:
    """Median / 90th percentile wall time of ``fn`` in milliseconds over ``n`` runs after ``warmup``."""
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": statistics.median(times), "p90_ms": float(np.percentile(times, 90)), "n": n}


def train_one_epoch(model, loader, device, max_steps: int | None = None) -> dict:
    """One epoch exactly like train.py (AdamW, AMP on GPU); returns wall time and peak GPU memory."""
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    criterion = nn.CrossEntropyLoss()
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    t0, steps = time.perf_counter(), 0
    for pre, post, y in loader:
        if max_steps and steps >= max_steps:
            break
        pre, post, y = pre.to(device), post.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(pre, post), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        steps += 1
    _sync(device)
    out = {"seconds": time.perf_counter() - t0, "steps": steps}
    if device.type == "cuda":
        out["peak_alloc_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        out["peak_reserved_mb"] = torch.cuda.max_memory_reserved(device) / 2**20
    return out


@torch.no_grad()
def inference_peak_mb(model, pre, post, device) -> float | None:
    if device.type != "cuda":
        return None
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model(pre, post)
    _sync(device)
    return torch.cuda.max_memory_allocated(device) / 2**20


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--test-disasters", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir (trained checkpoints for inference timing)")
    ap.add_argument("--upsample", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--latency-runs", type=int, default=200)
    ap.add_argument("--cpu-latency-runs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output prefix (.json and .md)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = make_datasets(args.shards, args.test_disasters, 0.1, args.seed)
    env = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "cpu": platform.processor(), "torch": torch.__version__, "cpu_threads": torch.get_num_threads(),
           "train_buildings": len(ds["train"]), "test_buildings": len(ds["test"]),
           "batch_size": args.batch_size, "upsample": args.upsample, "workers": 0}
    print(env)
    pre1, post1, _ = ds["test"][0]
    batch = [ds["test"][i] for i in range(args.batch_size)]
    preb, postb = torch.stack([b[0] for b in batch]), torch.stack([b[1] for b in batch])

    results = {"env": env, "models": {}}
    for spec in args.runs:
        name, run = spec.split("=", 1)
        run = Path(run)
        run_args = json.loads((run / "results.json").read_text())["args"]
        model_name, bb = run_args["model"], run_args.get("backbone", "resnet18")
        src = json.loads((run / "results.json").read_text())
        r = {"model": model_name, "backbone": bb, "test_macro_f1": src.get("test", {}).get("macro_f1"),
             "params_millions": count_params(build_model(model_name, False, backbone=bb)) / 1e6,
             "gflops_per_building": count_flops(build_model(model_name, False, upsample=args.upsample, backbone=bb)),
             "checkpoint_mb": (run / "best.pt").stat().st_size / 2**20}

        # training: fresh ImageNet-initialised model, one full epoch on the training split
        seed_everything(args.seed)
        model = build_model(model_name, pretrained=True, upsample=args.upsample, backbone=bb).to(device)
        loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True, num_workers=0,
                            pin_memory=device.type == "cuda")
        with PowerMeter() as pm:
            r["train_epoch"] = train_one_epoch(model, loader, device)
        r["train_energy"] = pm.result()
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # inference with the trained checkpoint (fp32, as in evaluation)
        model = build_model(model_name, pretrained=False, upsample=args.upsample, backbone=bb).to(device)
        model.load_state_dict(torch.load(run / "best.pt", map_location=device))
        model.eval()
        p1, q1 = pre1[None].to(device), post1[None].to(device)
        with torch.no_grad():
            r["latency_gpu_batch1"] = time_runs(lambda: model(p1, q1), args.latency_runs, 20, device)
            pb, qb = preb.to(device), postb.to(device)
            r["batch_ms_gpu"] = time_runs(lambda: model(pb, qb), 50, 5, device)
        r["batch_throughput_per_s"] = args.batch_size / (r["batch_ms_gpu"]["median_ms"] / 1000)
        r["inference_peak_alloc_mb"] = inference_peak_mb(model, preb.to(device), postb.to(device), device)
        test_loader = DataLoader(ds["test"], batch_size=args.batch_size, num_workers=0)
        _sync(device)
        t0 = time.perf_counter()
        with PowerMeter() as pm, torch.no_grad():
            for pre, post, _ in test_loader:
                model(pre.to(device), post.to(device)).argmax(1).cpu()
            _sync(device)
        r["test_set_seconds"] = time.perf_counter() - t0
        r["test_energy"] = pm.result()
        r["joules_per_1000_buildings"] = r["test_energy"]["joules"] / len(ds["test"]) * 1000
        cpu_model = model.to("cpu")
        with torch.no_grad():
            r["latency_cpu_batch1"] = time_runs(lambda: cpu_model(pre1[None], post1[None]),
                                                args.cpu_latency_runs, 5, torch.device("cpu"))
        del model, cpu_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        results["models"][name] = r
        print(name, json.dumps(r))

    save_json(results, Path(args.out).with_suffix(".json"))
    head = ("| model | test macro-F1 | params (M) | GFLOPs / building | checkpoint (MB) | train s/epoch | train kJ/epoch | "
            f"peak GPU MB train | peak GPU MB infer (batch {args.batch_size}) | GPU latency ms (batch 1) | "
            f"CPU latency ms (batch 1) | test-set s ({env['test_buildings']}) | J / 1000 buildings |")
    lines = [head, "|" + "---|" * 13]
    nan = float("nan")
    for name, r in results["models"].items():
        lines.append(f"| {name} | {r['test_macro_f1'] if r['test_macro_f1'] is not None else nan:.3f} | "
                     f"{r['params_millions']:.2f} | {r['gflops_per_building']:.2f} | {r['checkpoint_mb']:.1f} | "
                     f"{r['train_epoch']['seconds']:.1f} | {r['train_energy']['joules'] / 1000:.1f} | "
                     f"{r['train_epoch'].get('peak_alloc_mb', nan):.0f} | {r['inference_peak_alloc_mb'] or nan:.0f} | "
                     f"{r['latency_gpu_batch1']['median_ms']:.2f} | {r['latency_cpu_batch1']['median_ms']:.1f} | "
                     f"{r['test_set_seconds']:.1f} | {r['joules_per_1000_buildings']:.0f} |")
    Path(args.out).with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
