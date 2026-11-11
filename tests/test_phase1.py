"""Tests for the stage-2 additions: label metadata, multi-seed comparison, robustness transforms,
label noise / custom splits, GHSL sampling helpers and the human-evaluation sample."""

import json
import math

import numpy as np
import pytest

from xbd_damage.labels import lnglat_centres, read_post_label


def _write_tile(tmp_path, with_pre=True):
    lab = tmp_path / "train" / "labels"
    lab.mkdir(parents=True)
    poly_xy = "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"
    poly_ll = "POLYGON ((10.0 20.0, 10.2 20.0, 10.2 20.2, 10.0 20.2, 10.0 20.0))"
    post = {
        "metadata": {"disaster": "toy-fire", "disaster_type": "fire", "capture_date": "2020-01-11T10:00:00.000Z",
                     "off_nadir_angle": 25.5, "sun_elevation": 40.0, "gsd": 2.0},
        "features": {
            "xy": [{"properties": {"feature_type": "building", "subtype": "destroyed", "uid": "b1"}, "wkt": poly_xy}],
            "lng_lat": [{"properties": {"feature_type": "building", "subtype": "destroyed", "uid": "b1"}, "wkt": poly_ll}],
        },
    }
    (lab / "toy-fire_00000001_post_disaster.json").write_text(json.dumps(post))
    if with_pre:
        pre = {"metadata": {"capture_date": "2020-01-01T10:00:00.000Z", "off_nadir_angle": 12.0, "gsd": 1.8},
               "features": {"xy": [], "lng_lat": []}}
        (lab / "toy-fire_00000001_pre_disaster.json").write_text(json.dumps(pre))
    return lab / "toy-fire_00000001_post_disaster.json"


def test_lnglat_centre_drops_closing_vertex():
    data = {"features": {"lng_lat": [{"properties": {"uid": "a"},
                                      "wkt": "POLYGON ((0 0, 2 0, 2 2, 0 2, 0 0))"}]}}
    assert lnglat_centres(data)["a"] == pytest.approx((1.0, 1.0))


def test_read_post_label_adds_location_and_dates(tmp_path):
    b = read_post_label(_write_tile(tmp_path))[0]
    assert (b.lon, b.lat) == pytest.approx((10.1, 20.1))
    assert b.pre_date == "2020-01-01" and b.post_date == "2020-01-11"
    assert b.days_between == pytest.approx(10.0)
    assert b.off_nadir_pre == 12.0 and b.off_nadir_post == 25.5 and b.gsd_pre == 1.8


def test_read_post_label_without_pre_file_still_works(tmp_path):
    b = read_post_label(_write_tile(tmp_path, with_pre=False))[0]
    assert b.label == "destroyed" and b.pre_date == "" and math.isnan(b.days_between)


# ------------------------------------------------------------------ label noise and the extra splits
def test_adjacent_label_noise_only_moves_one_level():
    from xbd_damage.splits import adjacent_label_noise

    y = np.repeat(np.arange(4), 5000)
    noisy = adjacent_label_noise(y, 0.2, seed=0)
    moved = noisy != y
    assert abs(moved.mean() - 0.2) < 0.01
    assert (np.abs(noisy - y)[moved] == 1).all() and noisy.min() >= 0 and noisy.max() <= 3
    assert np.array_equal(adjacent_label_noise(y, 0.0), y)


def test_random_tile_split_keeps_tiles_together():
    from xbd_damage.splits import random_tile_split

    tiles = np.array([f"d{i % 3}_{i // 7}" for i in range(3000)])
    lab = random_tile_split(tiles, 0.15, 0.1, seed=0)
    for t in np.unique(tiles):
        assert len(set(lab[tiles == t])) == 1
    share = {s: (lab == s).mean() for s in ("train", "val", "test")}
    assert 0.08 < share["test"] < 0.22 and share["train"] > 0.6


# ------------------------------------------------------------------ failure analysis
def test_edge_fraction_matches_crop_rule():
    import pandas as pd

    from xbd_damage.failure_analysis import edge_fraction

    df = pd.DataFrame({"x0": [500, 0, 1000], "y0": [500, 500, 1000], "x1": [540, 40, 1024], "y1": [540, 540, 1024]})
    f = edge_fraction(df)
    assert f[0] == 0                                # well inside the tile
    assert f[1] == pytest.approx(10 / 60)           # 60 px window centred at x=20 spans -10..50: 10 px of 60 outside
    # corner building 24 px wide: window 36 px centred at 1012 spans 994..1030, 30 of 36 px inside per axis
    assert f[2] == pytest.approx(1 - (30 / 36) ** 2)


# ------------------------------------------------------------------ human evaluation statistics
def test_kappas_on_known_cases():
    from xbd_damage.human_eval import cohen_kappa, fleiss_kappa

    a = np.array([0, 1, 2, 3] * 25)
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, a, weights="quadratic") == pytest.approx(1.0)
    # off by one everywhere is punished less by the quadratic (ordinal) kappa
    b = np.clip(a + 1, 0, 3)
    assert cohen_kappa(a, b, weights="quadratic") > cohen_kappa(a, b)
    # textbook example (Fleiss 1971 style): perfect agreement -> 1, independent raters -> about 0
    assert fleiss_kappa(np.stack([a, a, a], 1)) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(fleiss_kappa(rng.integers(0, 4, (4000, 3)))) < 0.03


# ------------------------------------------------------------------ GHSL context
def test_window_sums_match_brute_force():
    from xbd_damage.ghsl import window_sums

    a = np.random.default_rng(0).random((7, 9))
    for size in (3, 5):
        r = size // 2
        p = np.pad(a, r)
        brute = np.array([[p[i:i + size, j:j + size].sum() for j in range(9)] for i in range(7)])
        np.testing.assert_allclose(window_sums(a, size), brute)


def test_sample_population_on_a_tiny_raster(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    from xbd_damage.ghsl import sample_population

    arr = np.zeros((10, 10), dtype=np.float32)
    arr[5, 5] = 100
    arr[0, 0] = -200  # nodata style value
    path = tmp_path / "pop.tif"
    with rasterio.open(path, "w", driver="GTiff", height=10, width=10, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(0, 10, 1, 1), nodata=-200) as dst:
        dst.write(arr, 1)
    # cell (5,5) covers lon 5..6, lat 4..5 ; its neighbour (5,6) covers lon 6..7
    out = sample_population(np.array([5.5, 6.5, 0.5, 50.0]), np.array([4.5, 4.5, 9.5, 50.0]), str(path))
    assert out.loc[0, "pop_cell"] == 100 and out.loc[0, "pop_3x3"] == 100
    assert out.loc[1, "pop_cell"] == 0 and out.loc[1, "pop_3x3"] == 100  # neighbour sees it in its window
    assert out.loc[2, "ghsl_missing"] == 1 and out.loc[3, "ghsl_missing"] == 1  # nodata cell, outside grid
    assert out.loc[0, "ghsl_missing"] == 0


# ------------------------------------------------------------------ robustness transforms
torch = pytest.importorskip("torch")


def test_corruptions_keep_shape_and_range():
    from xbd_damage.robustness import SEVERITIES, _gen, corrupt

    x = torch.rand(6, 3, 32, 32)
    for name, sevs in SEVERITIES.items():
        if name == "jpeg":
            continue
        y = corrupt(x, name, sevs[-1], _gen(name, 4, 0, "cpu"))
        assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1, name
        assert not torch.allclose(y, x), name


def test_corruptions_are_reproducible_across_models():
    from xbd_damage.robustness import _gen, corrupt

    x = torch.rand(4, 3, 16, 16)
    a = corrupt(x, "noise", 0.1, _gen("noise", 2, 0, "cpu"))
    b = corrupt(x, "noise", 0.1, _gen("noise", 2, 0, "cpu"))
    assert torch.equal(a, b)


def test_blur_and_shift_sanity():
    from xbd_damage.robustness import gaussian_blur, shift_images

    flat = torch.full((1, 3, 16, 16), 0.5)
    assert torch.allclose(gaussian_blur(flat, 2.0), flat, atol=1e-6)  # blurring a flat image changes nothing
    img = torch.zeros(1, 1, 9, 9)
    img[0, 0, 4, 4] = 1
    g = torch.Generator().manual_seed(0)
    moved = shift_images(img, 2.0, g)
    assert moved[0, 0, 4, 4] < 0.5 and abs(float(moved.sum()) - 1) < 0.05  # the dot moved, not lost


def test_histogram_match_copies_reference_distribution():
    from xbd_damage.robustness import histogram_match

    src, ref = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8) * 0.3 + 0.6
    m = histogram_match(src, ref)
    assert torch.allclose(m.reshape(2, 3, -1).sort(-1).values, ref.reshape(2, 3, -1).sort(-1).values)
    # and the spatial order of the source is kept (brightest source pixel gets the brightest value)
    assert torch.equal(m.reshape(2, 3, -1).argmax(-1), src.reshape(2, 3, -1).argmax(-1))


def test_jpeg_roundtrip_shape():
    from xbd_damage.robustness import jpeg_uint8

    x = (np.random.default_rng(0).random((3, 16, 16, 3)) * 255).astype(np.uint8)
    y = jpeg_uint8(x, 10)
    assert y.shape == x.shape and y.dtype == np.uint8 and not np.array_equal(x, y)


def test_pgd_stays_inside_eps_ball():
    from xbd_damage.models import build_model
    from xbd_damage.robustness import attack

    torch.manual_seed(0)
    model = build_model("siamese", pretrained=False, num_classes=4, upsample=None).eval()
    pre, post = torch.rand(2, 3, 32, 32), torch.rand(2, 3, 32, 32)
    y = torch.tensor([0, 3])
    eps = 4 / 255
    adv = attack(model, pre, post, y, eps, steps=3)
    assert float((adv - post).abs().max()) <= eps + 1e-6 and float(adv.min()) >= 0 and float(adv.max()) <= 1


# ------------------------------------------------------------------ backbones (accuracy vs compute)
def test_every_backbone_builds_for_every_model():
    from xbd_damage.models import BACKBONES, build_model, count_flops, count_params

    pre, post = torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64)
    for b in BACKBONES:
        for m in ("post_only", "early", "siamese"):
            model = build_model(m, pretrained=False, upsample=None, backbone=b).eval()
            with torch.no_grad():
                assert model(pre, post).shape == (2, 4), (b, m)
        assert count_params(build_model("siamese", False, backbone=b)) > 1e6
    # the default must stay exactly the network all stage-1 checkpoints were trained with
    assert round(count_params(build_model("siamese", False)) / 1e6, 2) == 11.57
    assert count_flops(build_model("siamese", False, backbone="mobilenet_v3_large")) < count_flops(build_model("siamese", False))


# ------------------------------------------------------------------ multimodal late fusion
def test_context_fusion_shapes_and_context_matters():
    from xbd_damage.fusion import ContextFusion

    torch.manual_seed(0)
    for image_model in ("post_only", "siamese"):
        m = ContextFusion(image_model, ctx_dim=4, pretrained=False).eval()
        pre, post = torch.rand(3, 3, 32, 32), torch.rand(3, 3, 32, 32)
        a = m(pre, post, torch.zeros(3, 4))
        b = m(pre, post, torch.tensor([[2.0, -1.0, 3.0, 0.0]] * 3))
        assert a.shape == (3, 4) and not torch.allclose(a, b)


def test_context_matrix_join_and_missing(tmp_path):
    import pandas as pd

    from xbd_damage.datasets import context_matrix

    data = {"tile_id": np.array(["t1", "t1", "t2"]), "uid": np.array(["a", "b", "c"]),
            "disaster": np.array(["d1", "d1", "d2"])}
    pd.DataFrame({"tile_id": ["t1", "t2", "t1"], "uid": ["b", "c", "a"],
                  "log_pop_cell": [1.0, 2.0, 3.0], "log_pop_3x3": [4.0, 5.0, 6.0], "log_pop_5x5": [7.0, 8.0, 9.0],
                  "ghsl_missing": [0, 1, 0]}).to_csv(tmp_path / "c.csv", index=False)
    C = context_matrix(data, str(tmp_path / "c.csv"))
    assert C.shape == (3, 4)
    np.testing.assert_allclose(C[0], [3, 6, 9, 0])        # joined by tile + uid, not by row order
    np.testing.assert_allclose(C[2], [0, 0, 0, 1])        # missing -> zeros + flag
    C2 = context_matrix(data, str(tmp_path / "c.csv"), mask_disasters=["d1"])
    assert (C2[:2, -1] == 1).all() and (C2[:2, :-1] == 0).all()


# ------------------------------------------------------------------ multi-seed aggregation / calibration
def test_ece_zero_when_confidence_matches_accuracy():
    from xbd_damage.aggregate import expected_calibration_error

    rng = np.random.default_rng(0)
    n = 20000
    probs = np.full((n, 4), 0.1)
    probs[:, 0] = 0.7                       # always 70% sure of class 0
    y = np.where(rng.random(n) < 0.7, 0, 1)  # and right 70% of the time
    assert expected_calibration_error(probs, y) < 0.01
    y_bad = np.ones(n, dtype=int)           # never right but 70% sure -> ECE = 0.7
    assert expected_calibration_error(probs, y_bad) == pytest.approx(0.7, abs=1e-6)


def test_risk_coverage_keeps_most_confident_first():
    from xbd_damage.aggregate import risk_coverage

    probs = np.array([[0.9, 0.1, 0, 0], [0.4, 0.6, 0, 0], [0.3, 0.3, 0.4, 0], [0.97, 0.01, 0.01, 0.01]])
    y = np.array([0, 0, 2, 0])
    rc = risk_coverage(probs, y, coverages=[0.5, 1.0])
    assert rc["accuracy"][0] == 1.0          # the two most confident are both right
    assert rc["accuracy"][1] == pytest.approx(0.75)
    assert rc["damaged_share_of_deferred"][0] == pytest.approx(0.5)


def _fake_run(path, y, probs, uid, seed):
    from xbd_damage.metrics import summarize
    from xbd_damage.utils import save_json

    path.mkdir(parents=True)
    save_json({"test": summarize(y, probs.argmax(1)), "best_val_macro_f1": 0.8 + 0.01 * seed,
               "train_seconds": 600.0}, path / "results.json")
    np.savez_compressed(path / "test_predictions.npz", probs=probs, y=y, uid=uid,
                        tile_id=np.array([f"t{i // 5}" for i in range(len(y))]),
                        disaster=np.array(["d"] * len(y)))


def test_aggregate_end_to_end(tmp_path, monkeypatch):
    from xbd_damage import aggregate

    rng = np.random.default_rng(1)
    n = 200
    y = rng.integers(0, 4, n)
    uid = np.array([f"b{i}" for i in range(n)])
    for model, skill in (("weak", 0.3), ("strong", 0.8)):
        for s in range(3):
            logits = rng.normal(size=(n, 4))
            logits[np.arange(n), y] += 3 * skill
            p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            _fake_run(tmp_path / f"{model}_s{s}", y, p, uid, s)
    out = tmp_path / "res" / "agg"
    monkeypatch.setattr("sys.argv", ["aggregate", "--name", "toy",
                                     "--group", f"weak={tmp_path}/weak_s*", f"strong={tmp_path}/strong_s*",
                                     "--pairs", "weak:strong", "--n-boot", "50",
                                     "--out", str(out), "--fig-dir", str(tmp_path / "figs")])
    aggregate.main()
    res = json.loads(out.with_suffix(".json").read_text())
    assert res["models"]["strong"]["seeds"]["n_seeds"] == 3
    assert res["models"]["strong"]["seeds"]["macro_f1"]["mean"] > res["models"]["weak"]["seeds"]["macro_f1"]["mean"]
    assert res["bootstrap"]["strong - weak"]["macro_f1"]["diff"] > 0
    assert len(list((tmp_path / "figs").glob("seeds_toy_*.png"))) == 4
    assert "—" not in out.with_suffix(".md").read_text(encoding="utf-8")
