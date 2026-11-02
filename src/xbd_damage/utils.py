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


def load_shards(shard_dir: str | Path, disasters: list[str] | None = None) -> dict[str, np.ndarray]:
    """Concatenate .npz crop shards. Adds a ``disaster`` array. Returns dict of numpy arrays."""
    shard_dir = Path(shard_dir)
    files = sorted(shard_dir.glob("*.npz"))
    if disasters is not None:
        files = [f for f in files if f.stem in set(disasters)]
    if not files:
        raise FileNotFoundError(f"no shards found in {shard_dir} (disasters={disasters})")
    parts: dict[str, list] = {k: [] for k in ("X", "y", "tile_id", "uid", "area", "disaster")}
    for f in files:
        with np.load(f) as z:
            n = len(z["y"])
            for k in ("X", "y", "tile_id", "uid", "area"):
                parts[k].append(z[k])
            parts["disaster"].append(np.full(n, f.stem))  # no dtype=str: that truncates to 1 char
    return {k: np.concatenate(v) for k, v in parts.items()}
