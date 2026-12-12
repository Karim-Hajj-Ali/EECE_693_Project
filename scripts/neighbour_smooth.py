"""Tile-neighbour smoothing of predicted class probabilities (TECHNICAL_NOTES 31.23).

    p'_i = (1 - lam) * p_i + lam * mean_{j in same tile, j != i} p_j

Uses only predictions (no labels). Buildings alone in their tile are unchanged.
"""
import numpy as np


def smooth(probs: np.ndarray, tiles: np.ndarray, lam: float) -> np.ndarray:
    if lam == 0:
        return probs
    probs = np.asarray(probs, np.float64)
    _, inv, cnt = np.unique(tiles, return_inverse=True, return_counts=True)
    sums = np.zeros((cnt.size, probs.shape[1]))
    np.add.at(sums, inv, probs)
    n_other = cnt[inv] - 1
    others = (sums[inv] - probs) / np.maximum(n_other, 1)[:, None]
    out = (1 - lam) * probs + lam * others
    out[n_other == 0] = probs[n_other == 0]
    return out


if __name__ == "__main__":  # self-check
    p = np.array([[1, 0], [0, 1], [0, 1], [1, 0.]])
    t = np.array(["a", "a", "a", "b"])
    s = smooth(p, t, 0.5)
    assert np.allclose(s[0], [0.5, 0.5]) and np.allclose(s[1], [0.25, 0.75]) and np.allclose(s[3], [1, 0])
    assert np.allclose(s.sum(1), 1)
    print("ok")
