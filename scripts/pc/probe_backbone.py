"""Step 0.5 of the final plan: does ResNet-50 fit in 8 GB at batch 64 with AMP, and how much slower
is it than ResNet-18? Random inputs, 64 px crops upsampled to 128 like the real runs, 10 warm-up and
40 timed training steps per (backbone, model). Also downloads the ImageNet weights once.

    python scripts/pc/probe_backbone.py --out ..\\xbd_work\\probe_backbone.json
"""
import argparse
import json
import time

import torch

from xbd_damage.models import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=64)
a = ap.parse_args()
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
res = {"gpu": torch.cuda.get_device_name(0), "total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9,
       "batch": a.batch, "runs": []}
for bb in ("resnet18", "resnet50"):
    for name in ("post_only", "early"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m = build_model(name, True, 4, 128, bb).to(dev)
        opt = torch.optim.AdamW(m.parameters(), 3e-4)
        scaler = torch.amp.GradScaler()
        pre = torch.randn(a.batch, 3, 64, 64, device=dev)
        post = torch.randn(a.batch, 3, 64, 64, device=dev)
        y = torch.randint(0, 4, (a.batch,), device=dev)
        for i in range(50):
            if i == 10:
                torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = torch.nn.functional.cross_entropy(m(pre, post), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        r = {"backbone": bb, "model": name, "ms_per_step": (time.time() - t0) / 40 * 1000,
             "peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        print(r, flush=True)
        res["runs"].append(r)
        del m, opt
json.dump(res, open(a.out, "w"), indent=1)
