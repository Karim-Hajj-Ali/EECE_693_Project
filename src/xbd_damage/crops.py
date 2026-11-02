"""Extract per-building pre/post crops and cache them as one .npz shard per disaster.

Each shard holds:
    X        uint8 (N, 2, S, S, 3)   [:,0]=pre-disaster crop, [:,1]=post-disaster crop
    y        int64 (N,)              damage class id (0..3)
    tile_id  str   (N,)              source tile (used to split without leakage)
    uid      str   (N,)
    area     float32 (N,)            building polygon area in pixels^2

Usage:
    python -m xbd_damage.crops --index data/index.csv --out data/crops --size 64
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def extract_crop(img: Image.Image, bbox: tuple[float, float, float, float],
                 size: int, context: float = 1.5, min_side: float = 32.0) -> np.ndarray:
    """Square crop centred on the building bbox with surrounding context, resized to size x size.

    Regions outside the tile are zero padded (PIL behaviour), so edge buildings keep their position.
    """
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(max(x1 - x0, y1 - y0) * context, min_side)
    half = side / 2.0
    box = (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    crop = img.crop(box).resize((size, size), Image.BILINEAR)
    return np.asarray(crop.convert("RGB"), dtype=np.uint8)


def build_shard(df_disaster: pd.DataFrame, size: int, context: float) -> dict[str, np.ndarray]:
    X, y, tiles, uids, areas = [], [], [], [], []
    for tile_id, g in df_disaster.groupby("tile_id", sort=False):
        pre_path, post_path = g.iloc[0]["pre_path"], g.iloc[0]["post_path"]
        if not (Path(pre_path).exists() and Path(post_path).exists()):
            continue
        with Image.open(pre_path) as pre_im, Image.open(post_path) as post_im:
            pre_im, post_im = pre_im.convert("RGB"), post_im.convert("RGB")
            for r in g.itertuples(index=False):
                bbox = (r.x0, r.y0, r.x1, r.y1)
                X.append(np.stack([extract_crop(pre_im, bbox, size, context),
                                   extract_crop(post_im, bbox, size, context)]))
                y.append(r.label_id)
                tiles.append(tile_id)
                uids.append(r.uid)
                areas.append(r.area)
    return {
        "X": np.asarray(X, dtype=np.uint8).reshape(-1, 2, size, size, 3),
        "y": np.asarray(y, dtype=np.int64),
        "tile_id": np.asarray(tiles, dtype=str),
        "uid": np.asarray(uids, dtype=str),
        "area": np.asarray(areas, dtype=np.float32),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--size", type=int, default=64, help="crop side in pixels")
    ap.add_argument("--context", type=float, default=1.5, help="crop side = context * building size")
    ap.add_argument("--max-per-disaster", type=int, default=10000,
                    help="uniform random subsample per disaster (keeps the natural class mix); 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disasters", nargs="*", default=None, help="only these disasters")
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    disasters = args.disasters or sorted(df.disaster.unique())

    for d in disasters:
        sub = df[df.disaster == d]
        if args.max_per_disaster and len(sub) > args.max_per_disaster:
            sub = sub.sample(args.max_per_disaster, random_state=args.seed)
        shard = build_shard(sub, args.size, args.context)
        np.savez_compressed(out / f"{d}.npz", **shard)
        print(f"{d:28s} {len(shard['y']):6d} crops "
              f"(class counts {np.bincount(shard['y'], minlength=4).tolist()})")


if __name__ == "__main__":
    main()
