"""Disaster-aware train / val / test splits.

Test = whole disasters that never appear in training (cross-disaster generalisation).
Val  = a fraction of *tiles* from the training disasters (tile-level so buildings from the
       same image never end up on both sides of the split).
"""

from __future__ import annotations

import hashlib

import numpy as np


def _tile_bucket(tile_id: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) for a tile."""
    h = hashlib.sha1(f"{seed}:{tile_id}".encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def assign_split(disaster: str, tile_id: str, test_disasters: set[str],
                 val_frac: float = 0.1, seed: int = 0) -> str:
    if disaster in test_disasters:
        return "test"
    return "val" if _tile_bucket(tile_id, seed) < val_frac else "train"


def split_mask(disasters: np.ndarray, tile_ids: np.ndarray, split: str,
               test_disasters: list[str], val_frac: float = 0.1, seed: int = 0) -> np.ndarray:
    tset = set(test_disasters)
    labels = np.array([assign_split(d, t, tset, val_frac, seed) for d, t in zip(disasters, tile_ids)])
    return labels == split


def random_tile_split(tile_ids: np.ndarray, test_frac: float, val_frac: float = 0.1, seed: int = 0) -> np.ndarray:
    """The split most papers report on: random *tiles* from every disaster go to test.

    Still tile level (no building from one image on both sides), but every test disaster was also
    seen in training. We only use it to show how much more optimistic this is than holding out whole
    disasters. Returns an array of "train" / "val" / "test" strings.
    """
    out = []
    for t in tile_ids:
        if _tile_bucket(t, f"random-test-{seed}") < test_frac:
            out.append("test")
        else:
            out.append("val" if _tile_bucket(t, seed) < val_frac else "train")
    return np.array(out)


def adjacent_label_noise(y: np.ndarray, rate: float, seed: int = 0, n_classes: int = 4) -> np.ndarray:
    """Move a random `rate` share of labels one damage level up or down (0 -> 1, 3 -> 2).

    This is the kind of mistake annotators actually make (minor vs major is hard to call), unlike
    uniform noise that could turn "destroyed" into "no damage".
    """
    rng = np.random.default_rng(seed + 1000)
    y = np.asarray(y).copy()
    flip = rng.random(len(y)) < rate
    step = np.where(rng.random(len(y)) < 0.5, -1, 1)
    step = np.where(y == 0, 1, np.where(y == n_classes - 1, -1, step))
    y[flip] = y[flip] + step[flip]
    return y
