"""Tests for the 31.28 head / decision code (synthetic features, CPU, no checkpoint needed)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


DIS = ["guatemala-volcano", "hurricane-florence", "hurricane-matthew", "hurricane-michael",
       "santa-rosa-wildfire", "socal-fire"]


def _features(path, signal, rng_seed):
    rng = np.random.default_rng(rng_seed)
    n_per, d = 120, 16
    y = np.tile(np.arange(4), n_per * len(DIS) // 4)
    rng2 = np.random.default_rng(0)                       # same labels/ids for both files
    rng2.shuffle(y)
    feat = rng.normal(size=(len(y), d)).astype(np.float32)
    feat[np.arange(len(y)), y] += signal
    dis = np.repeat(DIS, n_per)
    np.savez(path, feat=feat, uid=np.array([f"u{i}" for i in range(len(y))]), y=y,
             tile_id=np.array([f"t{i // 6}" for i in range(len(y))]), disaster=dis)


def test_masks_hold_out_matthew_and_test():
    m = _load("satmae_head")
    d = {"disaster": np.array(DIS)}
    tr, va, te = m.masks(d, "fires")
    assert te.tolist() == [False, False, False, False, True, True]
    assert va.tolist() == [False, False, True, False, False, False]
    assert not (tr & (va | te)).any()
    tr2, _, _ = m.masks(d, "fires", matthew_in_train=True)
    assert tr2[2] and not tr2[4:].any()


def test_rule_matches_experts_decide():
    m, e = _load("satmae_head"), _load("experts_decide")
    for c, r in (([0.32, 0.33, 0.34], [0.30, 0.30, 0.31]), ([0.36, 0.30, 0.30], [0.30, 0.30, 0.30])):
        assert m.rule(c, r) == e.rule(c, r)


def test_decide_then_test_end_to_end(tmp_path):
    m = _load("satmae_head")
    m.HP.update(epochs=20, batch=32)                       # small synthetic set: enough steps to learn
    sat, img = tmp_path / "s.npz", tmp_path / "i.npz"
    _features(sat, 3.0, 1)                                 # informative
    _features(img, 0.0, 2)                                 # noise
    out = tmp_path / "r.json"
    m.main(["--sat", str(sat), "--img", str(img), "--out", str(out), "--stage", "decide"])
    r = json.loads(out.read_text())
    assert "test" not in r
    for s in ("michael", "fires"):
        assert r["decision"][s]["rule_31_2"]["kept"]       # clear signal beats noise
    m.main(["--sat", str(sat), "--img", str(img), "--out", str(out), "--stage", "test"])
    r = json.loads(out.read_text())
    t = r["test"]["fires"]
    assert t["n_test"] == 240 and "refit_with_matthew" in t
    assert t["selection_heads"]["satmae"]["macro_f1"] > t["selection_heads"]["imagenet"]["macro_f1"]


def test_test_stage_refuses_without_decision(tmp_path):
    m = _load("satmae_head")
    sat = tmp_path / "s.npz"
    _features(sat, 1.0, 1)
    out = tmp_path / "r.json"
    out.write_text("{}")
    with pytest.raises(SystemExit):
        m.main(["--sat", str(sat), "--img", str(sat), "--out", str(out), "--stage", "test"])


def test_feature_pooling_shape_and_patch_mean():
    timm = pytest.importorskip("timm")
    f = _load("satmae_frozen")
    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0).eval()
    X = np.random.default_rng(0).integers(0, 255, (3, 64, 64, 3), dtype=np.uint8)
    out = f.features(model, X, (0.5,) * 3, (0.5,) * 3, torch.device("cpu"), batch=2)
    assert out.shape == (3, model.embed_dim) and out.dtype == np.float32
    x = torch.nn.functional.interpolate(torch.from_numpy(X[:1]).permute(0, 3, 1, 2).float() / 255, size=(224, 224),
                                        mode="bilinear", align_corners=False)
    with torch.no_grad():
        ref = model.forward_features((x - 0.5) / 0.5)[:, 1:].mean(1).numpy()
    assert np.allclose(out[:1], ref, atol=1e-4)
