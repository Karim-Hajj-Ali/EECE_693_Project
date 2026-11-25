"""Footprint mask channel (crops.py --mask, train.py --mask) and the size x crowding analysis."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from xbd_damage.crops import build_shard, crop_box, crowding, extract_crop, footprint_mask
from xbd_damage.footprint_analysis import (analyse, bootstrap_delta, crowd_bins, load_meta, macro_f1_batch,
                                           scores_from_cm, cm_of)
from xbd_damage.index import build_index
from xbd_damage.labels import label_path_for, read_post_label, read_tile_footprints
from xbd_damage.metrics import summarize
from xbd_damage.synth import generate
from xbd_damage.utils import load_shards


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def test_mask_lines_up_with_the_crop():
    # a 40x20 building at (100..140, 50..70); crop window = 1.5 x 40 = 60 px, centred
    poly = square(100, 50, 140, 70)
    box = crop_box((100, 50, 140, 70))
    assert box == (90, 30, 150, 90)
    m = footprint_mask([poly], box, 60, supersample=1)
    # 1 output pixel = 1 tile pixel here, so the mask is exactly the building
    assert m.sum() == pytest.approx(800, abs=2)
    ys, xs = np.nonzero(m > 0.5)
    assert xs.min() == 10 and xs.max() == 49 and ys.min() == 20 and ys.max() == 39
    # an image with a bright building in the same place: the bright crop pixels are the mask pixels
    img = np.zeros((200, 200, 3), np.uint8)
    img[50:70, 100:140] = 255
    crop = extract_crop(Image.fromarray(img), (100, 50, 140, 70), 60)
    assert np.array_equal(crop[..., 0] > 127, m > 0.5)
    # small buildings get the 32 px minimum window
    assert crop_box((100, 100, 110, 110)) == (89, 89, 121, 121)


def test_supersampled_mask_has_soft_edges_and_same_area():
    poly = square(10.5, 10.5, 30.5, 20.5)  # half-pixel offsets -> border pixels half covered
    box = (0, 0, 64, 64)
    m = footprint_mask([poly], box, 64)
    assert 0.0 < m[10, 20] < 1.0 and m[15, 20] == 1.0 and m[15, 5] == 0.0
    assert m.sum() == pytest.approx(200, rel=0.03)
    # at half the resolution each output pixel covers 4 tile pixels: same area in tile units
    assert footprint_mask([poly], box, 32).sum() * 4 == pytest.approx(200, rel=0.03)


def test_crowding_counts_only_buildings_inside_the_window():
    target = square(100, 100, 140, 140)  # window = (90, 90, 150, 150)
    inside = square(142, 100, 160, 110)  # sticks into the window on the right
    corner_only = square(151, 151, 170, 170)  # just outside the window
    far = square(300, 300, 320, 320)
    m, n, other, tf = crowding(target, [inside, corner_only, far], crop_box((100, 100, 140, 140)), 64)
    assert n == 1
    assert other == pytest.approx(8 * 10 / 3600, rel=0.1) and tf == pytest.approx(1600 / 3600, rel=0.02)
    assert m.max() == pytest.approx(1.0)


@pytest.fixture
def synth(tmp_path):
    generate(tmp_path / "xbd", n_disasters=2, tiles_per_disaster=4, seed=0)
    return build_index(tmp_path / "xbd")


def test_footprints_use_the_same_uids_as_the_index(synth):
    for post_path, g in synth.groupby("post_path"):
        fps, all_polys = read_tile_footprints(label_path_for(post_path))
        assert set(g.uid.astype(str)) <= set(fps)
        assert len(all_polys) >= len(fps)
        b = {x.uid: x for x in read_post_label(label_path_for(post_path))}
        for uid, poly in fps.items():
            assert poly[:, 0].min() == b[uid].x0 and poly[:, 1].max() == b[uid].y1


def test_mask_shard_same_buildings_as_plain_shard(synth, tmp_path):
    d = synth[synth.disaster == synth.disaster.iloc[0]]
    plain = build_shard(d, 32, 1.5)
    masked = build_shard(d, 48, 1.5, mask=True)
    assert np.array_equal(plain["uid"], masked["uid"]) and np.array_equal(plain["y"], masked["y"])
    n = len(masked["y"])
    assert masked["X"].shape == (n, 2, 48, 48, 3) and masked["M"].shape == (n, 48, 48)
    assert masked["M"].dtype == np.uint8 and masked["M"].max() == 255
    # the building is in the middle of its crop
    centre = masked["M"][:, 20:28, 20:28].mean(axis=(1, 2))
    assert (centre > 100).mean() > 0.9
    assert masked["n_other"].min() >= 0 and (masked["other_frac"] <= 1).all()
    # load_shards picks up the extra keys, and only when every shard has them
    np.savez_compressed(tmp_path / "a.npz", **masked)
    np.savez_compressed(tmp_path / "b.npz", **masked)
    data = load_shards(tmp_path)
    assert data["M"].shape == (2 * n, 48, 48) and np.array_equal(data["M"][n:], masked["M"])
    assert np.array_equal(data["X"][:n], masked["X"]) and list(np.unique(data["disaster"])) == ["a", "b"]
    meta = load_meta(tmp_path)
    assert len(meta) == 2 * n and "n_other" in meta
    np.savez_compressed(tmp_path / "b.npz", **build_shard(d, 48, 1.5))  # b without --mask
    assert "M" not in load_shards(tmp_path)


def test_crowd_bins_labels():
    b, labels = crowd_bins(np.array([0, 1, 2, 3, 5, 6, 40]), [0, 1, 3, 6])
    assert b.tolist() == [0, 1, 1, 2, 2, 3, 3]
    assert labels == ["0 other", "1-2 other", "3-5 other", "6+ other"]


def test_fast_scores_match_summarize():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    y[y == 2] = 1  # a class absent from y: both must skip it
    p = rng.integers(0, 4, 500)
    s, ref = scores_from_cm(cm_of(y, p)), summarize(y, p)
    assert s["macro_f1"] == pytest.approx(ref["macro_f1"]) and s["accuracy"] == pytest.approx(ref["accuracy"])
    assert macro_f1_batch(cm_of(y, p)[None])[0] == pytest.approx(ref["macro_f1"])


def test_bootstrap_delta_zero_for_identical_models_and_positive_for_better():
    rng = np.random.default_rng(1)
    n = 2000
    tiles = rng.integers(0, 80, n).astype(str)
    y = rng.integers(0, 4, n)
    bins = rng.integers(0, 2, n)
    bad = np.where(rng.random(n) < 0.4, y, rng.integers(0, 4, n))
    good = np.where(rng.random(n) < 0.8, y, rng.integers(0, 4, n))
    lo, hi = bootstrap_delta(tiles, y, bad, bad, bins, 2, 200)
    assert np.allclose(lo, 0) and np.allclose(hi, 0)
    lo, hi = bootstrap_delta(tiles, y, bad, good, bins, 2, 200)
    assert (lo > 0).all()


def test_analyse_reports_every_split_and_delta():
    rng = np.random.default_rng(2)
    n = 1200
    m = pd.DataFrame({"tile_id": rng.integers(0, 60, n).astype(str), "uid": np.arange(n).astype(str),
                      "area": rng.uniform(50, 3000, n), "n_other": rng.integers(0, 8, n)})
    y = rng.integers(0, 4, n)

    def fake(acc, s):
        r = np.random.default_rng(s)
        p = r.dirichlet(np.ones(4), n)
        hit = r.random(n) < acc
        p[hit, y[hit]] += 2
        return p / p.sum(1, keepdims=True)

    probs = {"ref": [fake(0.3, s) for s in range(3)], "mask": [fake(0.7, 10 + s) for s in range(3)]}
    res = analyse("t", m, y, probs, [0, 1, 3, 6], n_boot=100)
    assert set(res["splits"]) == {"all", "size", "crowding", "size_x_crowding"}
    assert len(res["splits"]["size"]) == 4 and len(res["splits"]["crowding"]) == 4
    assert sum(r["n"] for r in res["splits"]["size_x_crowding"]) == n
    allrow = res["splits"]["all"][0]["groups"]
    assert allrow["mask"]["delta_ensemble"] > 0.2 and allrow["mask"]["seeds_better"] == "3/3"
    assert allrow["mask"]["delta_ci95"][0] > 0
    assert "delta_ensemble" not in allrow["ref"]
