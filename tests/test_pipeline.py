"""Torch-free tests: parsing, splits, metrics, crop extraction and the classical baseline on synthetic data."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from xbd_damage.baseline import extract_features
from xbd_damage.crops import build_shard, extract_crop
from xbd_damage.index import build_index
from xbd_damage.labels import parse_wkt_polygon, polygon_area
from xbd_damage.metrics import confusion_matrix, harmonic_mean, summarize, three_class
from xbd_damage.splits import assign_split, split_mask
from xbd_damage.synth import generate


def test_parse_wkt_and_area():
    poly = parse_wkt_polygon("POLYGON ((0 0, 10 0, 10 5, 0 5, 0 0))")
    assert poly.shape == (5, 2)
    assert polygon_area(poly) == pytest.approx(50.0)


def test_parse_wkt_scientific_and_multipolygon():
    poly = parse_wkt_polygon("MULTIPOLYGON (((1e1 0, 20 0, 20 4.5, 1e1 4.5, 1e1 0)))")
    assert poly[0, 0] == 10.0 and poly.shape[0] == 5


def test_parse_wkt_rejects_garbage():
    with pytest.raises(ValueError):
        parse_wkt_polygon("POLYGON EMPTY")


def test_confusion_and_metrics_perfect():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    s = summarize(y, y)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == pytest.approx(1.0)
    assert s["damage_f1"] == pytest.approx(1.0, abs=1e-6) and s["ordinal_mae"] == 0.0
    assert confusion_matrix(y, y).trace() == 8


def test_damage_f1_zero_if_a_class_is_missed():
    y = np.array([0, 1, 2, 3])
    pred = np.array([0, 1, 2, 2])  # never predicts "destroyed"
    assert summarize(y, pred)["damage_f1"] == 0.0
    assert harmonic_mean(np.array([0.5, 0.5])) == pytest.approx(0.5, abs=1e-6)


def test_f1_averages_skip_classes_absent_from_test_set():
    y = np.array([0, 0, 1, 1, 2, 2])  # no "destroyed" building in this test set
    s = summarize(y, y)
    assert s["macro_f1"] == pytest.approx(1.0) and s["damage_f1"] == pytest.approx(1.0, abs=1e-6)
    assert s["scored_classes"] == ["no-damage", "minor-damage", "major-damage"]
    # a wrong prediction into the absent class still costs recall of the true class
    s = summarize(np.array([0, 0, 1, 1]), np.array([0, 3, 1, 1]))
    assert s["macro_f1"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert s["per_class"]["destroyed"]["support"] == 0


def test_three_class_merges_minor_and_major():
    # minor called major (and the other way) is a hit in the 3-class view, a miss in the 4-class one
    y = np.array([0, 1, 2, 3, 1, 2])
    pred = np.array([0, 2, 1, 3, 1, 2])
    s = summarize(y, pred)
    t = three_class(s["confusion_matrix"])
    assert t["macro_f1"] == 1.0 and t["accuracy"] == 1.0 and s["macro_f1"] < 1.0
    assert t["support"] == {"no-damage": 1, "damaged": 4, "destroyed": 1}
    # damaged called destroyed is still a miss; an empty class is left out of the average
    t2 = three_class(summarize(np.array([1, 1, 3]), np.array([3, 1, 3]))["confusion_matrix"])
    assert t2["support"]["no-damage"] == 0 and 0 < t2["macro_f1"] < 1


def test_paired_bootstrap_sign_and_identity():
    from xbd_damage.compare import paired_bootstrap

    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    tiles = np.repeat(np.arange(40), 10)
    worse = np.where(rng.random(400) < 0.5, y, (y + 1) % 4)  # half wrong
    r = paired_bootstrap(y, worse, y, tiles, n_boot=200)  # b = perfect predictions
    assert r["n_groups"] == 40
    assert r["macro_f1"]["diff"] > 0 and r["macro_f1"]["ci95"][0] > 0 and r["macro_f1"]["frac_b_better"] == 1.0
    same = paired_bootstrap(y, worse, worse, tiles, n_boot=50)
    assert same["accuracy"]["diff"] == 0.0 and same["accuracy"]["ci95"] == [0.0, 0.0]


def test_most_confident_errors_and_area_breakdown(tmp_path):
    from xbd_damage.evaluate import f1_by_area, most_confident_errors

    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    probs = np.full((8, 4), 0.1)
    probs[np.arange(8), y] = 0.7  # all correct ...
    probs[1] = [0.9, 0.05, 0.03, 0.02]  # ... except: wrong with p=0.9
    probs[6] = [0.1, 0.6, 0.2, 0.1]  # wrong with p=0.6
    assert most_confident_errors(probs, y).tolist() == [1, 6]
    assert most_confident_errors(probs, y, k=1).tolist() == [1]
    area = np.arange(8, dtype=float)
    r = f1_by_area(y, probs.argmax(1), area, tmp_path / "a.png")
    assert sum(sum(c) for c in r["class_counts"]) == 8 and len(r["per_class_f1"]) == 4


def test_knn_sources_and_neighbour_summary():
    from xbd_damage.major_analysis import knn_sources, neighbour_summary

    bank = np.eye(4, dtype=np.float32)  # 4 orthogonal unit vectors
    query = np.array([[0.9, 0.1, 0, 0], [0, 0, 0.2, 0.8]], dtype=np.float32)
    idx = knn_sources(query, bank, k=1, chunk=1)
    assert idx.ravel().tolist() == [0, 3]
    s = neighbour_summary(idx, np.array(["flood", "flood", "wind", "wind"]), np.array([2, 0, 2, 0]), ["flood"])
    assert s["group_share"] == 0.5 and s["group_major_share"] == 0.5 and s["other_major_share"] == 0.0
    assert neighbour_summary(np.zeros((0, 1), dtype=int), np.array([]), np.array([]), ["flood"]) == {"n": 0}


def test_osm_tile_bbox_and_snapshot_dates():
    from xbd_damage.osm_coverage import EVENT_START, snapshot_dates, tile_bbox

    gt = [-85.0, 5e-6, 0.0, 30.0, 0.0, -5e-6]  # north-up tile, 1024 px of 5e-6 degrees
    assert tile_bbox(gt) == pytest.approx((-85.0, 30.0 - 1024 * 5e-6, -85.0 + 1024 * 5e-6, 30.0))
    d = snapshot_dates("2018-10-07")
    assert d == {"pre_event": "2018-10-06", "plus_60d": "2018-12-06", "plus_365d": "2019-10-07"}
    assert len(EVENT_START) == 10


def test_gradcam_shapes_and_branches():
    import torch

    from xbd_damage.gradcam import center_fraction, gradcam
    from xbd_damage.models import build_model

    torch.manual_seed(0)
    pre, post = torch.randn(3, 3, 32, 32), torch.randn(3, 3, 32, 32)
    for name, branches in [("post_only", {"post"}), ("siamese", {"pre", "post"}), ("early", {"post"})]:
        model = build_model(name, pretrained=False)
        cams, pred = gradcam(model, pre, post)
        assert set(cams) == branches and pred.shape == (3,)
        for v in cams.values():
            assert v.shape == (3, 32, 32) and v.min() >= 0 and v.max() <= 1 + 1e-6
    m = np.zeros((2, 6, 6))
    m[0, 2:4, 2:4] = 1.0  # all mass in the centre
    m[1, 0, 0] = 1.0      # all mass in a corner
    assert center_fraction(m, context=1.5).tolist() == [1.0, 0.0]


def test_efficiency_helpers_on_cpu(synth_index):
    import torch
    from torch.utils.data import DataLoader

    from xbd_damage.datasets import CropPairs
    from xbd_damage.efficiency import time_runs, train_one_epoch
    from xbd_damage.models import build_model

    calls = []
    t = time_runs(lambda: calls.append(1), n=5, warmup=2, device=torch.device("cpu"))
    assert len(calls) == 7 and t["n"] == 5 and t["median_ms"] >= 0 and t["p90_ms"] >= t["median_ms"]
    d = synth_index[synth_index.disaster == "synth-disaster-a"]
    shard = build_shard(d, size=32, context=1.5)
    shard["disaster"] = np.full(len(d), "a")
    loader = DataLoader(CropPairs(shard, np.ones(len(d), dtype=bool)), batch_size=4)
    r = train_one_epoch(build_model("post_only", pretrained=False), loader, torch.device("cpu"), max_steps=2)
    assert r["steps"] == 2 and r["seconds"] > 0 and "peak_alloc_mb" not in r


def test_derangement_has_no_fixed_points():
    from xbd_damage.pre_ablation import derangement

    for n, seed in [(2, 0), (5, 1), (1000, 3)]:
        p = derangement(n, seed)
        assert sorted(p.tolist()) == list(range(n)) and not (p == np.arange(n)).any()


def test_pre_ablation_only_changes_pre(synth_index):
    import torch

    from xbd_damage.datasets import MEAN, STD, CropPairs
    from xbd_damage.pre_ablation import PreAblated

    d = synth_index[synth_index.disaster == "synth-disaster-a"]
    shard = build_shard(d, size=16, context=1.5)
    shard["disaster"] = np.full(len(d), "a")
    base = CropPairs(shard, np.ones(len(d), dtype=bool))
    for mode in ("zeros", "shuffled"):
        ds = PreAblated(base, mode, seed=0)
        pre, post, y = ds[0]
        pre0, post0, y0 = base[0]
        assert torch.equal(post, post0) and y == y0
        if mode == "zeros":
            assert torch.allclose(pre, ((torch.zeros(3, 1, 1) - MEAN) / STD).expand_as(pre))
        else:
            assert torch.equal(pre, base[int(ds.perm[0])][0])


def test_split_no_leakage_and_unseen_test():
    disasters = np.array(["a"] * 50 + ["b"] * 50 + ["c"] * 50)
    tiles = np.array([f"{d}_{i // 5}" for i, d in enumerate(disasters)])
    masks = {s: split_mask(disasters, tiles, s, ["c"], 0.2, 1) for s in ("train", "val", "test")}
    assert (masks["train"] | masks["val"] | masks["test"]).all()
    assert not (masks["train"] & masks["val"]).any() and not (masks["test"] & masks["train"]).any()
    assert set(disasters[masks["test"]]) == {"c"}
    for t in set(tiles):  # every tile lives in exactly one split
        assert sum(m[tiles == t].any() for m in masks.values()) == 1
    assert assign_split("c", "x", {"c"}) == "test"


def test_extract_crop_pads_outside_tile():
    img = Image.fromarray(np.full((50, 50, 3), 200, dtype=np.uint8))
    crop = extract_crop(img, (0, 0, 10, 10), size=32)
    assert crop.shape == (32, 32, 3) and crop.dtype == np.uint8
    assert crop[0, 0].max() == 0  # top-left corner is outside the tile -> zero padding


@pytest.fixture(scope="module")
def synth_index(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    generate(root, n_disasters=3, tiles_per_disaster=4, seed=0)
    return build_index(root)


def test_index_from_synthetic_xbd(synth_index):
    df = synth_index
    assert df.disaster.nunique() == 3 and df.label_id.between(0, 3).all()
    assert (df.x1 > df.x0).all() and (df.area > 0).all()


def test_load_shards_keeps_full_disaster_names(synth_index, tmp_path):
    from xbd_damage.utils import load_shards

    for d, g in synth_index.groupby("disaster"):
        np.savez_compressed(tmp_path / f"{d}.npz", **build_shard(g, size=16, context=1.5))
    data = load_shards(tmp_path)
    assert set(data["disaster"]) == set(synth_index.disaster.unique())
    only_b = load_shards(tmp_path, ["synth-disaster-b"])
    assert set(only_b["disaster"]) == {"synth-disaster-b"}


def test_shard_and_features_shapes(synth_index):
    d = synth_index[synth_index.disaster == "synth-disaster-a"]
    shard = build_shard(d, size=32, context=1.5)
    assert shard["X"].shape == (len(d), 2, 32, 32, 3)
    feats = extract_features(shard["X"])
    assert feats.shape[0] == len(d) and np.isfinite(feats).all()
    np.testing.assert_allclose(extract_features(shard["X"], chunk_size=3), feats)
