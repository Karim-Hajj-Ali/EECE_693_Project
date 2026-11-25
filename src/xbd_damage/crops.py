"""Extract per-building pre/post crops and cache them as one .npz shard per disaster.

Each shard holds:
    X        uint8 (N, 2, S, S, 3)   [:,0]=pre-disaster crop, [:,1]=post-disaster crop
    y        int64 (N,)              damage class id (0..3)
    tile_id  str   (N,)              source tile (used to split without leakage)
    uid      str   (N,)
    area     float32 (N,)            building polygon area in pixels^2

With --mask the shard also holds the footprint of the building being judged, and how crowded its
crop is (used by xbd_damage.footprint_analysis):
    M           uint8 (N, S, S)   footprint of THIS building in the crop (0 = outside, 255 = inside,
                                  values in between on the border, drawn at 4x and averaged down)
    n_other     int16 (N,)        number of OTHER buildings that overlap the crop
    other_frac  float32 (N,)      share of the crop covered by other buildings
    target_frac float32 (N,)      share of the crop covered by this building

The footprints are read from the label JSON next to the images (<split>/labels/), so the index does
not need to be rebuilt. The pre and post crops share one mask: xBD gives a single polygon per
building and the two images are aligned.

Usage:
    python -m xbd_damage.crops --index data/index.csv --out data/crops --size 64
    python -m xbd_damage.crops --index data/index.csv --out data/crops128 --size 128 --mask
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from PIL import Image

from .labels import label_path_for, read_tile_footprints

SUPERSAMPLE = 4  # footprints are drawn at 4x the crop size and averaged down, so small houses keep their shape


def crop_box(bbox: tuple[float, float, float, float], context: float = 1.5,
             min_side: float = 32.0) -> tuple[int, int, int, int]:
    """Square window (in tile pixels) centred on the building bbox: context x its larger side, at least min_side."""
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    side = max(max(x1 - x0, y1 - y0) * context, min_side)
    half = side / 2.0
    return int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))


def extract_crop(img: Image.Image, bbox: tuple[float, float, float, float],
                 size: int, context: float = 1.5, min_side: float = 32.0) -> np.ndarray:
    """Square crop centred on the building bbox with surrounding context, resized to size x size.

    Regions outside the tile are zero padded (PIL behaviour), so edge buildings keep their position.
    """
    crop = img.crop(crop_box(bbox, context, min_side)).resize((size, size), Image.BILINEAR)
    return np.asarray(crop.convert("RGB"), dtype=np.uint8)


def footprint_mask(polys: list[np.ndarray], box: tuple[int, int, int, int], size: int,
                   supersample: int = SUPERSAMPLE) -> np.ndarray:
    """Rasterise polygons (tile pixel coords) into the crop window ``box`` at size x size.

    Returns float32 in [0, 1]: the share of each output pixel covered by the polygons, estimated from
    supersample x supersample sub-pixel centres. Uses the same window as extract_crop, so the mask lines
    up with the image pixel for pixel. Polygon coordinates are continuous (pixel j spans [j, j+1)).
    """
    bx0, by0, bx1, by1 = box
    big = size * supersample
    sx, sy = big / max(bx1 - bx0, 1), big / max(by1 - by0, 1)
    canvas = np.zeros((big, big), dtype=bool)
    for p in polys:
        q = np.column_stack([(p[:, 0] - bx0) * sx, (p[:, 1] - by0) * sy])
        # only test the sub-pixels inside the polygon's bounding box
        c0, c1 = max(int(np.floor(q[:, 0].min())), 0), min(int(np.ceil(q[:, 0].max())), big)
        r0, r1 = max(int(np.floor(q[:, 1].min())), 0), min(int(np.ceil(q[:, 1].max())), big)
        if c1 <= c0 or r1 <= r0:
            continue
        yy, xx = np.mgrid[r0:r1, c0:c1]
        centres = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
        inside = MplPath(q).contains_points(centres).reshape(r1 - r0, c1 - c0)
        canvas[r0:r1, c0:c1] |= inside
    return canvas.reshape(size, supersample, size, supersample).mean(axis=(1, 3), dtype=np.float32)


def _poly_boxes(polys: list[np.ndarray]) -> np.ndarray:
    if not polys:
        return np.zeros((0, 4))
    return np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in polys])


def crowding(target: np.ndarray, others: list[np.ndarray], box: tuple[int, int, int, int],
             size: int) -> tuple[np.ndarray, int, float, float]:
    """(target mask, number of other buildings in the crop, share covered by them, share covered by target)."""
    m = footprint_mask([target], box, size)
    ob = _poly_boxes(others)
    bx0, by0, bx1, by1 = box
    hit = ((ob[:, 2] > bx0) & (ob[:, 0] < bx1) & (ob[:, 3] > by0) & (ob[:, 1] < by1)) if len(ob) else np.zeros(0, bool)
    near = [others[i] for i in np.flatnonzero(hit)]
    other = footprint_mask(near, box, size) if near else np.zeros_like(m)
    # a neighbour counts only if some of it is really inside the window (bbox overlap is not enough
    # for rotated or L-shaped buildings)
    # (checked on a coarse 32 px grid, which is enough to tell inside from outside and fast)
    n = sum(1 for p in near if footprint_mask([p], box, 32, supersample=2).max() > 0) if near else 0
    return m, n, float(np.clip(other - m, 0, 1).mean()), float(m.mean())


def _same_poly(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.allclose(a, b)


def build_shard(df_disaster: pd.DataFrame, size: int, context: float, mask: bool = False) -> dict[str, np.ndarray]:
    X, y, tiles, uids, areas = [], [], [], [], []
    M, n_other, other_frac, target_frac = [], [], [], []
    missing_fp = 0
    for tile_id, g in df_disaster.groupby("tile_id", sort=False):
        pre_path, post_path = g.iloc[0]["pre_path"], g.iloc[0]["post_path"]
        if not (Path(pre_path).exists() and Path(post_path).exists()):
            continue
        if mask:
            lp = label_path_for(post_path)
            if not lp.exists():
                raise FileNotFoundError(f"--mask needs the label file next to the images: {lp}")
            fps, all_polys = read_tile_footprints(lp)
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
                if mask:
                    box = crop_box(bbox, context)
                    target = fps.get(str(r.uid))
                    if target is None:  # should not happen; fall back to the bbox so the row is still usable
                        missing_fp += 1
                        target = np.array([[r.x0, r.y0], [r.x1, r.y0], [r.x1, r.y1], [r.x0, r.y1]])
                    others = [p for p in all_polys if not _same_poly(p, target)]
                    m, n, of, tf = crowding(target, others, box, size)
                    M.append(np.round(m * 255).astype(np.uint8))
                    n_other.append(n)
                    other_frac.append(of)
                    target_frac.append(tf)
    out = {
        "X": np.asarray(X, dtype=np.uint8).reshape(-1, 2, size, size, 3),
        "y": np.asarray(y, dtype=np.int64),
        "tile_id": np.asarray(tiles, dtype=str),
        "uid": np.asarray(uids, dtype=str),
        "area": np.asarray(areas, dtype=np.float32),
    }
    if mask:
        out.update(M=np.asarray(M, dtype=np.uint8).reshape(-1, size, size),
                   n_other=np.asarray(n_other, dtype=np.int16),
                   other_frac=np.asarray(other_frac, dtype=np.float32),
                   target_frac=np.asarray(target_frac, dtype=np.float32))
        if missing_fp:
            print(f"  warning: {missing_fp} buildings had no polygon in their label file (bbox used)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--out", default="data/crops")
    ap.add_argument("--size", type=int, default=64, help="crop side in pixels")
    ap.add_argument("--context", type=float, default=1.5, help="crop side = context * building size")
    ap.add_argument("--max-per-disaster", type=int, default=10000,
                    help="uniform random subsample per disaster (keeps the natural class mix); 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--disasters", nargs="*", default=None, help="only these disasters")
    ap.add_argument("--mask", action="store_true",
                    help="also store the footprint mask of each building and how crowded its crop is")
    args = ap.parse_args()

    df = pd.read_csv(args.index)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    disasters = args.disasters or sorted(df.disaster.unique())

    for d in disasters:
        sub = df[df.disaster == d]
        # same sample as without --mask / at another --size, so runs on different shard folders are
        # scored on exactly the same buildings
        if args.max_per_disaster and len(sub) > args.max_per_disaster:
            sub = sub.sample(args.max_per_disaster, random_state=args.seed)
        shard = build_shard(sub, args.size, args.context, args.mask)
        np.savez_compressed(out / f"{d}.npz", **shard)
        extra = ""
        if args.mask and len(shard["y"]):
            extra = (f", median {np.median(shard['n_other']):.0f} other buildings per crop, "
                     f"{(shard['n_other'] > 0).mean():.0%} of crops contain another building")
        print(f"{d:28s} {len(shard['y']):6d} crops "
              f"(class counts {np.bincount(shard['y'], minlength=4).tolist()}){extra}")


if __name__ == "__main__":
    main()
