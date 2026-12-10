"""64 px crops for the base runs, made from the 96 px crops on this PC (the original 64 px shards
are on the laptop only). Both are the same square window around the building (1.5 x its larger
side, crops.crop_box), so downsampling the 96 px crop to 64 px gives the 64 px view of the same
window; the only difference to crops.py --size 64 is one extra bilinear resampling step.

    python scripts/pc/derive_crops64.py --src ..\\xbd_work\\crops96 --dst ..\\xbd_work\\crops64
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--size", type=int, default=64)
a = ap.parse_args()
dst = Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.src).glob("*.npz")):
    out = dst / f.name
    if out.exists():
        print("exists", out.name)
        continue
    d = dict(np.load(f, allow_pickle=False))
    X = d["X"]
    n = X.shape[0]
    Y = np.empty((n, 2, a.size, a.size, 3), dtype=np.uint8)
    for i in range(n):
        for k in range(2):
            Y[i, k] = np.asarray(Image.fromarray(X[i, k]).resize((a.size, a.size), Image.BILINEAR))
    d["X"] = Y
    d.pop("M", None)  # the base runs have no mask channel
    tmp = dst / (f.stem + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(out)
    print(f"{f.name}: {n} buildings -> {a.size} px")
