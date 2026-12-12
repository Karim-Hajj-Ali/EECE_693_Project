"""AdaBN (TECHNICAL_NOTES 31.22): per-disaster BN re-estimation on unlabelled crops."""
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_new_losses import _shards  # noqa: E402


def test_adabn_end_to_end(tmp_path):
    shards = _shards(tmp_path)
    out = tmp_path / "run"
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run([sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "post_only",
                        "--no-pretrained", "--max-steps", "2", "--batch-size", "8", "--workers", "0", "--epochs", "2",
                        "--swa-last", "1", "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b",
                        "--val-frac", "0.25", "--diag-tile-val", "--upsample", "32", "--ordinal", "--resume",
                        "--out", str(out)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    for target in ("val", "test"):
        r = subprocess.run([sys.executable, "-m", "xbd_damage.adabn", "--runs", str(out), "--target", target],
                           capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
        z = np.load(out / f"adabn_{target}.npz")
        for k in ("probs_plain", "probs_tta", "probs_plain_adabn", "probs_tta_adabn"):
            assert z[k].shape == (len(z["y"]), 4) and np.allclose(z[k].sum(1), 1, atol=1e-4)
    # the unadapted pass reproduces train.py's own test predictions
    ref = np.load(out / "test_predictions.npz")
    z = np.load(out / "adabn_test.npz")
    assert (ref["probs"].argmax(1) == z["probs_plain"].argmax(1)).mean() > 0.99


def test_subset_keeps_rows():
    from xbd_damage.adabn import subset

    class D:
        pass
    d = D()
    for k in ("idx", "y", "disaster", "tile_id", "uid", "area"):
        setattr(d, k, np.arange(6))
    d.augment = True
    s = subset(d, np.array([1, 0, 1, 0, 0, 1], bool))
    assert s.y.tolist() == [0, 2, 5] and s.idx.tolist() == [0, 2, 5] and s.augment is False and d.augment is True
