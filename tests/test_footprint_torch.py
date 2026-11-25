"""PyTorch part of the footprint-mask tests (skipped when torch is not installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from xbd_damage.crops import build_shard  # noqa: E402
from xbd_damage.index import build_index  # noqa: E402
from xbd_damage.synth import generate  # noqa: E402
from xbd_damage.utils import load_shards  # noqa: E402


@pytest.fixture
def synth(tmp_path):
    generate(tmp_path / "xbd", n_disasters=2, tiles_per_disaster=4, seed=0)
    return build_index(tmp_path / "xbd")



def test_first_conv_copies_rgb_and_zeroes_mask():
    from xbd_damage.models import _first_conv, _widen_first_conv

    old = torch.nn.Conv2d(3, 8, 3, bias=False)
    new = _first_conv(old, groups=2, mask=True)
    assert new.weight.shape == (8, 8, 3, 3)
    assert torch.allclose(new.weight[:, 0:3], old.weight / 2) and torch.allclose(new.weight[:, 4:7], old.weight / 2)
    assert (new.weight[:, 3] == 0).all() and (new.weight[:, 7] == 0).all()
    # without a mask it is the old 6-channel widening, so old early-fusion checkpoints still load
    assert torch.allclose(_first_conv(old, 2, False).weight, _widen_first_conv(old, 6).weight)


@pytest.mark.parametrize("name,ch", [("post_only", 4), ("early", 8), ("siamese", 4)])
def test_mask_models_ignore_the_mask_at_init(name, ch):
    from xbd_damage.models import build_model

    model = build_model(name, pretrained=False, upsample=64, mask=True).eval()
    first = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][0]
    assert first.in_channels == ch
    x = torch.randn(2, 4, 32, 32)
    x0, x1 = x.clone(), x.clone()
    x0[:, 3], x1[:, 3] = 0.0, 1.0
    with torch.no_grad():
        assert torch.allclose(model(x0, x0), model(x1, x1), atol=1e-5)
    assert model(x, x).shape == (2, 4)


def test_plain_models_unchanged_shape():
    from xbd_damage.models import build_model

    model = build_model("early", pretrained=False).eval()
    first = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)][0]
    assert first.in_channels == 6 and not model.mask


def test_dataset_mask_follows_the_same_augmentation(synth, tmp_path):
    from xbd_damage.datasets import MEAN, STD, CropPairs

    d = synth[synth.disaster == synth.disaster.iloc[0]]
    shard = build_shard(d, 32, 1.5, mask=True)
    np.savez_compressed(tmp_path / "x.npz", **shard)
    data = load_shards(tmp_path)
    plain = CropPairs(data, np.ones(len(data["y"]), bool))
    with pytest.raises(ValueError):
        CropPairs({k: v for k, v in data.items() if k != "M"}, np.ones(len(data["y"]), bool), use_mask=True)
    aug = CropPairs(data, np.ones(len(data["y"]), bool), augment=True, use_mask=True)
    pre0, post0, y0 = plain[0]
    m0 = torch.from_numpy(data["M"][0]).float() / 255
    torch.manual_seed(0)
    for _ in range(12):
        pre, post, y = aug[0]
        assert pre.shape == (4, 32, 32) and y == y0
        assert torch.equal(pre[3], post[3])  # one mask for both images
        # find the flip/rotation the mask went through; the images must have gone through the same one
        found = False
        for fx in (False, True):
            for fy in (False, True):
                for k in range(4):
                    t = lambda a: torch.rot90(a.flip(-1) if fx else a, k, dims=(-2, -1)) if not fy else \
                        torch.rot90((a.flip(-1) if fx else a).flip(-2), k, dims=(-2, -1))
                    if torch.allclose(t(m0), pre[3]) and torch.allclose(t(pre0), pre[:3], atol=1e-5) \
                            and torch.allclose(t(post0), post[:3], atol=1e-5):
                        found = True
        assert found
    # the mask channel is not normalised, the image channels are normalised as before
    p, _, _ = CropPairs(data, np.ones(len(data["y"]), bool), use_mask=True)[0]
    assert torch.allclose(p[:3], pre0) and float(p[3].min()) >= 0 and float(p[3].max()) <= 1
    assert torch.allclose(pre0, (torch.from_numpy(data["X"][0, 0]).float().permute(2, 0, 1) / 255 - MEAN) / STD)


def test_resume_restores_model_optimiser_and_rng(tmp_path):
    import random

    from xbd_damage.train import atomic_save, try_resume

    def make():
        torch.manual_seed(0)
        m = torch.nn.Linear(4, 2)
        o = torch.optim.AdamW(m.parameters(), lr=0.1)
        s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=5)
        return m, o, s, torch.amp.GradScaler(enabled=False)

    m, o, s, sc = make()
    m(torch.randn(3, 4)).sum().backward()
    o.step()
    s.step()
    path = tmp_path / "last.pt"
    atomic_save({"epoch": 1, "best": 0.5, "train_time": 1.0, "model": m.state_dict(), "opt": o.state_dict(),
                 "sched": s.state_dict(), "scaler": sc.state_dict(), "rng_torch": torch.get_rng_state(),
                 "rng_np": np.random.get_state(), "rng_py": random.getstate(), "rng_cuda": None}, path)
    assert not (tmp_path / "last.pt.tmp").exists()
    expected_next = torch.rand(3)
    m2, o2, s2, sc2 = make()
    ck = try_resume(path, m2, o2, s2, sc2)
    assert ck["epoch"] == 1 and ck["best"] == 0.5
    assert torch.equal(m2.weight, m.weight) and s2.last_epoch == s.last_epoch
    assert o2.state_dict()["state"][0]["step"] == o.state_dict()["state"][0]["step"]
    assert torch.equal(torch.rand(3), expected_next)  # RNG continues where it was saved
    path.write_bytes(b"half a file")
    assert try_resume(path, *make()) is None
    assert try_resume(tmp_path / "missing.pt", *make()) is None
