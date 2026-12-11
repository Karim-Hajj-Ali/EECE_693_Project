"""Two views of the same crop (1.5x wide + centred 1.2x window), TECHNICAL_NOTES 31.16."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xbd_damage.models import build_model, center_view, count_params  # noqa: E402

from test_new_losses import _shards  # noqa: E402


def test_center_view_is_the_centred_window():
    x = torch.arange(96 * 96, dtype=torch.float32).reshape(1, 1, 96, 96)
    v = center_view(x, 0.8)
    assert v.shape[-1] == 77
    assert torch.equal(v, x[..., 9:86, 9:86])
    assert center_view(x, 1.0) is x


@pytest.mark.parametrize("name,mask", [("post_only", False), ("early", False), ("post_only", True)])
def test_two_view_shapes_and_shared_encoder(name, mask):
    one = build_model(name, False, 3, 64, mask=mask)
    two = build_model(name, False, 3, 64, mask=mask, views=(1.0, 0.8))
    # same encoder size; only the head sees twice the features
    assert count_params(two) - count_params(one) == one.head.in_features * 3
    c = 4 if mask else 3
    pre, post = torch.rand(5, c, 48, 48), torch.rand(5, c, 48, 48)
    two.eval()
    assert two(pre, post).shape == (5, 3)


def test_two_view_needs_upsample_and_no_siamese():
    with pytest.raises(ValueError):
        build_model("siamese", False, 4, 64, views=(1.0, 0.8))
    m = build_model("post_only", False, 4, None, views=(1.0, 0.8))
    with pytest.raises(ValueError):
        m(torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32))


def test_end_to_end_two_view_ordinal_then_tta(tmp_path):
    shards = _shards(tmp_path)
    out = tmp_path / "run"
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}
    cmd = [sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "post_only",
           "--no-pretrained", "--max-steps", "2", "--batch-size", "8", "--workers", "0", "--epochs", "3",
           "--swa-last", "2", "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b",
           "--val-frac", "0.25", "--diag-tile-val", "--upsample", "32", "--two-view", "0.8", "--ordinal",
           "--resume", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((out / "results.json").read_text())
    assert res["args"]["two_view"] == 0.8
    r = subprocess.run([sys.executable, "-m", "xbd_damage.tta_eval", "--runs", str(out)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    z = np.load(out / "test_probs_tta.npz")
    assert z["probs_tta"].shape[1] == 4 and np.allclose(z["probs_tta"].sum(1), 1, atol=1e-5)


def test_init_from_fine_tunes_from_given_weights(tmp_path):
    """An expert run starts from the generalist's weights (--init-from), trained on a subset of disasters."""
    shards = _shards(tmp_path)
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}
    base = [sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "post_only",
            "--no-pretrained", "--max-steps", "2", "--batch-size", "8", "--workers", "0",
            "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b", "--val-frac", "0.25",
            "--diag-tile-val", "--upsample", "32", "--two-view", "0.8", "--ordinal", "--resume"]
    g = tmp_path / "gen"
    r = subprocess.run(base + ["--epochs", "2", "--swa-last", "1", "--out", str(g)], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    e = tmp_path / "exp"
    r = subprocess.run(base + ["--epochs", "1", "--swa-last", "1", "--lr", "1e-4", "--init-from", str(g / "best.pt"),
                               "--exclude-train", "synth-disaster-c", "--out", str(e)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "initialised from" in r.stdout
    res = json.loads((e / "results.json").read_text())
    assert "synth-disaster-c" not in res["split_info"]["train"]["disasters"]
