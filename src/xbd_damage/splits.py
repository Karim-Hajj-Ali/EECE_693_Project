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
