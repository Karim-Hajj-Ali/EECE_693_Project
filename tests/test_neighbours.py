"""Tests for neighbour context v1 (TECHNICAL_NOTES 31.23): smoothing and the decision script."""
import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smooth_mixes_only_tile_mates_and_keeps_rows_normalised():
    smooth = _load("neighbour_smooth").smooth
    p = np.array([[1, 0], [0, 1], [0, 1], [1, 0.]])
    t = np.array(["a", "a", "a", "b"])
    s = smooth(p, t, 0.5)
    assert np.allclose(s[0], [0.5, 0.5]) and np.allclose(s[1], [0.25, 0.75])
    assert np.allclose(s[3], p[3])          # alone in its tile: unchanged
    assert np.allclose(s.sum(1), 1)
    assert smooth(p, t, 0.0) is p           # lambda 0 is the identity


def test_rule_is_31_2():
    rule = _load("neighbour_decide").rule
    assert rule([0.32, 0.33, 0.34], [0.30, 0.30, 0.31])["kept"]           # clear gain, 3/3 above
    assert not rule([0.30, 0.31, 0.29], [0.30, 0.30, 0.31])["kept"]       # within noise
    r = rule([0.36, 0.30, 0.30], [0.30, 0.30, 0.30])                      # mean gain, only 1/3 above
    assert r["seeds_above"] == 1 and not r["kept"]


def test_decide_reads_only_val_and_tiles_are_unique_per_disaster(tmp_path):
    nd = _load("neighbour_decide")
    rng = np.random.default_rng(0)
    n = 400
    for s in range(3):
        d = tmp_path / f"p1b_base_fires_s{s}"
        d.mkdir()
        y = rng.integers(0, 4, n)
        probs = rng.dirichlet(np.ones(4), n)
        probs[np.arange(n), y] += 0.5                                   # informative but noisy
        probs /= probs.sum(1, keepdims=True)
        np.savez(d / "val_predictions.npz", probs=probs, y=y, uid=np.arange(n), tile_id=np.arange(n) // 8)
    res = nd.decide(tmp_path, "fires")                                   # no test file exists: must not be needed
    assert set(res["means"]) == {"0.0", "0.1", "0.2", "0.3", "0.5"}
    assert res["lam_star"] in nd.GRID and isinstance(res["kept"], bool)
    json.dumps(res)
    z = {"tile_id": np.array(["t1", "t1"]), "disaster": np.array(["santa-rosa-wildfire", "socal-fire"])}

    class Z(dict):
        files = list(z)
    assert len(set(nd.tiles_of(Z(z)))) == 2                              # same tile id, different disasters
