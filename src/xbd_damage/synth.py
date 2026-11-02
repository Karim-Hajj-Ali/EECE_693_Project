"""Generate a tiny SYNTHETIC dataset in the xBD directory layout.

This exists only to smoke-test the pipeline (parsing -> crops -> training -> evaluation) on a
machine without the real data. Numbers obtained on it mean nothing and must never be reported.

Usage:
    python -m xbd_damage.synth --out data/synth --disasters 3 --tiles 8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import DAMAGE_CLASSES

TILE = 256


def _smooth_noise(rng, size, scale=16):
    small = rng.random((size // scale + 2, size // scale + 2, 3))
    img = Image.fromarray((small * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def _make_tile(rng, tint, n_buildings=12):
    base = 0.35 * _smooth_noise(rng, TILE) + 0.35 + 0.15 * tint  # each "disaster" has its own tint
    pre = base.copy()
    post = base.copy()
    feats_pre, feats_post = [], []
    for i in range(n_buildings):
        w, h = rng.integers(14, 34, size=2)
        x0, y0 = rng.integers(4, TILE - 40, size=2)
        x1, y1 = x0 + w, y0 + h
        cls = int(rng.choice(4, p=[0.55, 0.15, 0.15, 0.15]))
        roof = rng.uniform(0.55, 0.9)
        pre[y0:y1, x0:x1] = roof
        patch = np.full((h, w, 3), roof, dtype=np.float32)
        if cls == 0:
            patch += rng.normal(0, 0.01, patch.shape)
        elif cls == 1:
            patch += rng.normal(0, 0.05, patch.shape)
        elif cls == 2:
            patch = 0.6 * patch + 0.4 * np.array([0.35, 0.28, 0.22]) + rng.normal(0, 0.12, patch.shape)
        else:
            patch = np.array([0.30, 0.27, 0.25]) + rng.normal(0, 0.18, patch.shape)
        post[y0:y1, x0:x1] = np.clip(patch, 0, 1)
        wkt = f"POLYGON (({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"
        uid = f"uid-{rng.integers(1e9)}-{i}"
        feats_pre.append({"properties": {"feature_type": "building", "uid": uid}, "wkt": wkt})
        feats_post.append({"properties": {"feature_type": "building", "uid": uid,
                                          "subtype": DAMAGE_CLASSES[cls]}, "wkt": wkt})
    post += rng.normal(0, 0.01, post.shape)  # slight capture difference
    to_img = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    return to_img(pre), to_img(post), feats_pre, feats_post


def generate(out: str | Path, n_disasters: int = 3, tiles_per_disaster: int = 8, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    out = Path(out)
    img_dir, lab_dir = out / "train" / "images", out / "train" / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for d in range(n_disasters):
        name = f"synth-disaster-{chr(ord('a') + d)}"
        names.append(name)
        tint = rng.uniform(-0.5, 0.5, size=3).astype(np.float32)
        for t in range(tiles_per_disaster):
            tile = f"{name}_{t:08d}"
            pre, post, fpre, fpost = _make_tile(rng, tint)
            pre.save(img_dir / f"{tile}_pre_disaster.png")
            post.save(img_dir / f"{tile}_post_disaster.png")
            meta = {"disaster": name, "disaster_type": "synthetic", "sensor": "synthetic",
                    "gsd": 0.5, "width": TILE, "height": TILE}
            for suffix, feats in (("pre", fpre), ("post", fpost)):
                with open(lab_dir / f"{tile}_{suffix}_disaster.json", "w") as f:
                    json.dump({"features": {"xy": feats}, "metadata": {**meta, "img_name": tile}}, f)
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--disasters", type=int, default=3)
    ap.add_argument("--tiles", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names = generate(args.out, args.disasters, args.tiles, args.seed)
    print("generated:", ", ".join(names), "->", args.out)


if __name__ == "__main__":
    main()
