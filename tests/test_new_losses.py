"""C5 focal loss, C6 ordinal head, C7 photometric jitter (TECHNICAL_NOTES 31.8)."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xbd_damage.batches import photometric_jitter  # noqa: E402
from xbd_damage.crops import build_shard  # noqa: E402
from xbd_damage.index import build_index  # noqa: E402
from xbd_damage.models import ordinal_probs  # noqa: E402
from xbd_damage.synth import generate  # noqa: E402
from xbd_damage.train import make_criterion  # noqa: E402


def test_ordinal_probs_are_a_distribution():
    torch.manual_seed(0)
    p = ordinal_probs(torch.randn(500, 3) * 3)
    assert p.shape == (500, 4) and (p >= 0).all()
    assert torch.allclose(p.sum(1), torch.ones(500), atol=1e-6)
    # confident "more than k" for every k -> destroyed; confident "not more than 0" -> no damage
    assert ordinal_probs(torch.tensor([[9., 9., 9.]])).argmax(1).item() == 3
    assert ordinal_probs(torch.tensor([[-9., -9., -9.]])).argmax(1).item() == 0
    assert ordinal_probs(torch.tensor([[9., -9., -9.]])).argmax(1).item() == 1


def test_focal_with_gamma_zero_is_weighted_ce():
    torch.manual_seed(0)
    w = torch.tensor([0.5, 2.0, 1.5, 1.0])
    logits, y = torch.randn(64, 4), torch.randint(0, 4, (64,))
    ce = make_criterion(SimpleNamespace(ordinal=False, loss="ce", focal_gamma=2.0), w)(logits, y)
    f0 = make_criterion(SimpleNamespace(ordinal=False, loss="focal", focal_gamma=0.0), w)(logits, y)
    f2 = make_criterion(SimpleNamespace(ordinal=False, loss="focal", focal_gamma=2.0), w)(logits, y)
    assert torch.allclose(ce, f0, atol=1e-6) and f2 < f0


def test_ordinal_loss_prefers_the_right_order():
    w = torch.ones(4)
    crit = make_criterion(SimpleNamespace(ordinal=True, loss="ce", focal_gamma=2.0), w)
    y = torch.tensor([2])
    good = crit(torch.tensor([[5., 5., -5.]]), y)   # >0 yes, >1 yes, >2 no  == class 2
    bad = crit(torch.tensor([[-5., -5., -5.]]), y)
    assert good < 0.05 < bad


def test_photometric_jitter_range_and_independence():
    torch.manual_seed(0)
    x = torch.rand(16, 2, 3, 8, 8)
    out = photometric_jitter(x.clone(), 0.1)
    assert out.min() >= 0 and out.max() <= 1
    r = (out.mean((2, 3, 4)) / x.mean((2, 3, 4)))
    assert not torch.allclose(r[:, 0], r[:, 1])     # pre and post get different draws
    assert (r - 1).abs().max() < 0.25                 # mild


def _shards(tmp_path):
    generate(tmp_path / "xbd", n_disasters=4, tiles_per_disaster=6, seed=1)
    idx = build_index(tmp_path / "xbd")
    out = tmp_path / "crops"
    out.mkdir()
    for d, g in idx.groupby("disaster"):
        np.savez_compressed(out / f"{d}.npz", **build_shard(g, 32, 1.5, mask=False))
    return out


def test_clahe_keeps_shape_and_colour_and_raises_contrast():
    pytest.importorskip("cv2")
    from xbd_damage.batches import clahe_rgb

    rng = np.random.default_rng(0)
    low = (100 + rng.integers(0, 20, (3, 2, 64, 64, 1))).repeat(3, -1).astype(np.uint8)  # flat grey
    out = clahe_rgb(low)
    assert out.shape == low.shape and out.dtype == np.uint8
    assert out.std() > low.std()                      # local contrast stretched
    assert np.abs(out[..., 0].astype(int) - out[..., 1]).max() <= 2   # grey stays grey


@pytest.mark.parametrize("extra", [["--loss", "focal"], ["--ordinal"], ["--photometric", "0.1"], ["--clahe"]])
def test_end_to_end(tmp_path, extra):
    if "--clahe" in extra:
        pytest.importorskip("cv2")
    shards = _shards(tmp_path)
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "early",
           "--no-pretrained", "--max-steps", "2", "--batch-size", "8", "--workers", "0", "--epochs", "3",
           "--swa-last", "2", "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b",
           "--val-frac", "0.25", "--diag-tile-val", "--resume", "--out", str(out)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    p = np.load(out / "test_predictions.npz")["probs"]
    assert p.shape[1] == 4 and np.allclose(p.sum(1), 1, atol=1e-5)
    assert res["args"]["ordinal"] == ("--ordinal" in extra)
