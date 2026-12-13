from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

try:  # progress bars are optional
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


OPTIONAL_KEYS = ("M", "n_other", "other_frac", "target_frac")  # written by crops.py --mask


def load_shards(shard_dir: str | Path, disasters: list[str] | None = None,
                mmap_dir: str | Path | None = None) -> dict[str, np.ndarray]:
    """Concatenate .npz crop shards. Adds a ``disaster`` array. Returns dict of numpy arrays.

    The arrays are allocated once and filled shard by shard, so peak memory is the final size plus
    one shard (np.concatenate would hold everything twice, which matters for large crops).
    The footprint keys (M, n_other, ...) are loaded when every shard has them.

    mmap_dir: write the images (X) and masks (M) once to uncompressed .npy files in this folder and
    return them memory-mapped, read-only. The OS then keeps in RAM only what it has room for, so
    machines with less RAM than the crops still train (a little slower). The cache is rebuilt
    automatically when the shards change.
    """
    shard_dir = Path(shard_dir)
    files = sorted(shard_dir.glob("*.npz"))
    if disasters is not None:
        files = [f for f in files if f.stem in set(disasters)]
    if not files:
        raise FileNotFoundError(f"no shards found in {shard_dir} (disasters={disasters})")
    sizes, shapes, keys = [], {}, None
    for f in files:
        with np.load(f) as z:
            sizes.append(len(z["y"]))
            have = set(z.files)
            keys = have if keys is None else keys & have
            if sizes[-1]:
                for k in ("X",) + OPTIONAL_KEYS:
                    if k in have and k not in shapes:
                        shapes[k] = (z[k].shape[1:], z[k].dtype)
    opt = [k for k in OPTIONAL_KEYS if k in keys and k in shapes]
    n = int(sum(sizes))
    x_shape, x_dtype = shapes.get("X", ((2, 0, 0, 3), np.uint8))
    big = {"X": ((n,) + tuple(x_shape), x_dtype)}
    for k in opt:
        big[k] = ((n,) + tuple(shapes[k][0]), shapes[k][1])

    cache = None
    if mmap_dir is not None:
        import hashlib

        sig = "|".join(f"{f.name}:{f.stat().st_size}:{int(f.stat().st_mtime)}" for f in files)
        cache = Path(mmap_dir) / f"{shard_dir.name}_{hashlib.sha1(sig.encode()).hexdigest()[:10]}"
        if (cache / "done.txt").exists():
            out = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in big}
            with np.load(cache / "small.npz") as z:
                out.update({k: z[k] for k in z.files})
            return out
        cache.mkdir(parents=True, exist_ok=True)
        out = {k: np.lib.format.open_memmap(cache / f"{k}.npy", mode="w+", dtype=dt, shape=sh)
               for k, (sh, dt) in big.items()}
    else:
        out = {k: np.empty(sh, dtype=dt) for k, (sh, dt) in big.items()}
    small: dict[str, list] = {k: [] for k in ("y", "tile_id", "uid", "area", "disaster")}
    pos = 0
    for f, m in zip(files, sizes):
        with np.load(f) as z:
            if m:
                if z["X"].shape[1:] != out["X"].shape[1:]:
                    raise ValueError(f"{f.name}: crop shape {z['X'].shape[1:]} differs from the other shards")
                out["X"][pos:pos + m] = z["X"]
                for k in opt:
                    out[k][pos:pos + m] = z[k]
            for k in ("y", "tile_id", "uid", "area"):
                small[k].append(z[k])
            small["disaster"].append(np.full(m, f.stem))  # no dtype=str: that truncates to 1 char
        pos += m
    small_arrays = {k: np.concatenate(v) for k, v in small.items()}
    if cache is not None:
        for k in big:
            out[k].flush()
        del out
        np.savez(cache / "small.npz", **small_arrays)
        (cache / "done.txt").write_text(f"{n} buildings from {shard_dir}\n")
        out = {k: np.load(cache / f"{k}.npy", mmap_mode="r") for k in big}
    out.update(small_arrays)
    return out


def shard_crop_size(shard_dir: str | Path) -> int | None:
    """Crop side of the shards in a folder, read from the .npy header only (no image data loaded)."""
    import zipfile

    for f in sorted(Path(shard_dir).glob("*.npz")):
        with zipfile.ZipFile(f) as zf, zf.open("X.npy") as fh:
            version = np.lib.format.read_magic(fh)
            read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, _ = read(fh)
            if shape[0]:
                return int(shape[2])
    return None


def check_crop_size(train_results: dict, shard_dir: str | Path) -> str | None:
    """Reason to skip a run when its crops were a different size from the shards given now, else None.

    Runs from before crop_size was recorded were all trained on 64 px crops.
    """
    trained = int(train_results.get("crop_size", 64))
    have = shard_crop_size(shard_dir)
    if have is not None and have != trained:
        return f"trained on {trained} px crops but {shard_dir} has {have} px crops"
    return None
