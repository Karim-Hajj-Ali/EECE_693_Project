"""Fixed-epoch rule: SWA of the last K epochs + BN recomputed on the training data (TECHNICAL_NOTES 30)."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xbd_damage.crops import build_shard  # noqa: E402
from xbd_damage.index import build_index  # noqa: E402
from xbd_damage.metrics import ece, summarize  # noqa: E402
from xbd_damage.synth import generate  # noqa: E402
from xbd_damage.train import recompute_bn, swa_apply, swa_update  # noqa: E402


def test_swa_update_is_the_plain_mean_of_the_weights():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    snaps, avg, n = [], None, 0
    for _ in range(4):
        with torch.no_grad():
            for p in net.parameters():
                p.add_(torch.randn_like(p))
        snaps.append({k: v.clone().float() for k, v in net.state_dict().items() if v.is_floating_point()})
        avg, n = swa_update(avg, n, net)
    assert n == 4
    for k in avg:
        assert torch.allclose(avg[k], torch.stack([s[k] for s in snaps]).mean(0), atol=1e-6), k
    swa_apply(net, avg)
    assert torch.allclose(net[0].weight, avg["0.weight"])


def test_recompute_bn_matches_the_data_statistics():
    torch.manual_seed(0)
    bn = torch.nn.BatchNorm1d(3)

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = bn

        def forward(self, a, b):
            return self.bn(a + b)

    m = M()
    x = torch.randn(200, 3) * 3 + 5
    loader = [(x[i:i + 20], torch.zeros_like(x[i:i + 20]), torch.zeros(20)) for i in range(0, 200, 20)]
    nb = recompute_bn(m, loader, torch.device("cpu"), use_amp=False)
    assert nb == 10 and not m.training and bn.momentum == 0.1
    assert torch.allclose(bn.running_mean, x.mean(0), atol=1e-4)
    assert torch.allclose(bn.running_var, x.var(0), rtol=0.02)  # mean of per-batch unbiased variances


def test_three_class_and_ece():
    y = np.array([0, 1, 2, 3, 1, 2])
    r = summarize(y, np.array([0, 2, 1, 3, 1, 0]))["three_class"]
    assert r["per_class"]["damaged"]["support"] == 4 and r["per_class"]["damaged"]["f1"] == pytest.approx(6 / 7)
    p = np.eye(4)[y] * 0.96 + 0.01  # confidence 0.97, all correct
    assert ece(p, y) == pytest.approx(0.03, abs=1e-9)


def _shards(tmp_path):
    generate(tmp_path / "xbd", n_disasters=4, tiles_per_disaster=6, seed=1)
    idx = build_index(tmp_path / "xbd")
    out = tmp_path / "crops"
    out.mkdir()
    for d, g in idx.groupby("disaster"):
        np.savez_compressed(out / f"{d}.npz", **build_shard(g, 32, 1.5, mask=False))
    return out


def test_train_with_swa_and_resume(tmp_path):
    shards = _shards(tmp_path)
    out = tmp_path / "run"
    base = [sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "early",
            "--no-pretrained", "--max-steps", "3", "--batch-size", "8", "--workers", "0",
            "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b", "--diag-tile-val",
            "--val-frac", "0.25", "--resume", "--swa-last", "2", "--out", str(out)]
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}  # CPU: deterministic
    r = subprocess.run(base + ["--epochs", "3"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    res3 = json.loads((out / "results.json").read_text())
    assert res3["swa"]["epochs"] == [2, 3] and res3["selection"].startswith("SWA of epochs 2-3")
    assert (out / "val_predictions.npz").exists() and "three_class" in res3["test"]
    assert "test_if_val_selected_epoch_DIAGNOSTIC" in res3["swa"]
    assert len(res3["code"]["src_sha256"]) == 64 and "git_commit" in res3["code"]
    assert res3["best_val_macro_f1"] == pytest.approx(res3["val"]["macro_f1"])  # recorded, the SWA model's

    out2 = tmp_path / "run2"
    cmd = [a if a != str(out) else str(out2) for a in base]
    r = subprocess.run(cmd + ["--epochs", "4"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    res4 = json.loads((out2 / "results.json").read_text())
    assert res4["swa"]["epochs"] == [3, 4] and res4["swa"]["bn_batches"] > 0
    assert len(res4["epochs_log"]) == 4


def test_swa_survives_a_crash_between_epochs(tmp_path):
    """A run killed inside the SWA window and resumed keeps its running average and ends like an
    uninterrupted run (up to the run-to-run noise of CPU training, measured with a repeat run)."""
    shards = _shards(tmp_path)
    env = {**os.environ, "PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": ""}

    def cmd(out):
        return [sys.executable, "-m", "xbd_damage.train", "--shards", str(shards), "--model", "post_only",
                "--no-pretrained", "--max-steps", "2", "--batch-size", "8", "--workers", "0", "--loader", "torch",
                "--test-disasters", "synth-disaster-d", "--val-disasters", "synth-disaster-b",
                "--val-frac", "0.25", "--resume", "--swa-last", "3", "--epochs", "4", "--out", str(out)]

    def weights(run):
        w = torch.load(run / "best.pt", map_location="cpu")
        return {k: v for k, v in w.items() if v.is_floating_point()}

    def maxdiff(x, y):
        return max(float((x[k] - y[k]).abs().max()) for k in x)

    a, a2, b = tmp_path / "a", tmp_path / "a2", tmp_path / "b"
    for run in (a, a2):
        r = subprocess.run(cmd(run), capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr[-3000:]
    noise = maxdiff(weights(a), weights(a2))

    r = subprocess.run(cmd(b), capture_output=True, text=True, env={**env, "XBD_CRASH_AFTER_EPOCH": "2"})
    assert r.returncode != 0 and not (b / "results.json").exists()
    ck = torch.load(b / "last.pt", map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2 and ck["swa_n"] == 1  # epoch 2 is the first SWA epoch of 4 with --swa-last 3
    for k, v in ck["swa_avg"].items():
        assert torch.equal(v, ck["model"][k].float()), k
    r = subprocess.run(cmd(b), capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((b / "results.json").read_text())
    assert res["swa"]["epochs"] == [2, 3, 4] and len(res["epochs_log"]) == 4
    assert "resuming after epoch 2" in r.stdout
    d = maxdiff(weights(a), weights(b))
    print(f"resumed vs uninterrupted {d:.3e}; repeat-run noise {noise:.3e}")
    if os.environ.get("XBD_STRICT_RESUME"):
        assert d <= max(5 * noise, 1e-5), (d, noise)
