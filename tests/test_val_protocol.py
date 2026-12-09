"""Matthew-style validation (whole held-out disaster) and the memory-mapped crop loading (numpy only)."""

import json

import numpy as np
import pytest

from xbd_damage.crops import build_shard
from xbd_damage.index import build_index
from xbd_damage.synth import generate
from xbd_damage.utils import load_shards
from xbd_damage.val_protocol import analyse, load_old, load_runs, spearman, to_markdown


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = tmp_path_factory.mktemp("vp")
    generate(root / "xbd", n_disasters=4, tiles_per_disaster=6, seed=1)
    idx = build_index(root / "xbd")
    out = root / "crops"
    out.mkdir()
    for d, g in idx.groupby("disaster"):
        np.savez_compressed(out / f"{d}.npz", **build_shard(g, 32, 1.5, mask=True))
    return out


def test_mmap_loading_matches_ram_loading(shards, tmp_path):
    a = load_shards(shards)
    b = load_shards(shards, mmap_dir=tmp_path)
    assert isinstance(b["X"], np.memmap) and not b["X"].flags.writeable
    for k in a:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    c = load_shards(shards, mmap_dir=tmp_path)  # second time: reuses the cache
    assert len(list(tmp_path.iterdir())) == 1 and np.array_equal(np.asarray(c["M"]), a["M"])


def test_spearman():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(spearman([1, 2], [1, 2]))


def test_val_protocol_report(tmp_path):
    runs = tmp_path / "runs"
    for m, b in (("post_only", 0.36), ("early", 0.38), ("siamese", 0.37)):
        for k in ("michael", "fires"):
            for s in range(3):
                d = runs / f"{m}_mval_{k}_s{s}"
                d.mkdir(parents=True)
                t = b + 0.001 * s
                json.dump({"test": {"macro_f1": t}, "best_val_macro_f1": t + 0.1, "best_val_tiles_macro_f1": 0.8 - t,
                           "best_epoch": 5 + s, "best_epoch_tiles": 5, "test_tile_selected": {"macro_f1": t - 0.01},
                           "train_seconds": 600}, open(d / "results.json", "w"))
    (runs / "something_else").mkdir()
    json.dump({"test": {"macro_f1": 0.1}}, open(runs / "something_else" / "results.json", "w"))
    new = load_runs(runs)
    assert len(new) == 18 and set(new.kind) == {"mval"}
    res = analyse(new, load_old(tmp_path), {})
    s = res["settings"]["michael"]
    assert s["ranking_agrees_with_test"] == {"matthew_val": True, "tile_val": False}
    assert s["run_level_spearman"]["matthew_val_vs_test"] > 0.9
    assert s["run_level_spearman"]["tile_val_vs_test"] < -0.9
    assert s["epoch_choice"]["matthew_better"] == 9
    r = res["refit"]["michael"]
    assert r["choice"] == "early" and r["refit_epochs"] == 6 and r["epochs"]["early"]["chosen_epochs"] == [5, 6, 7]
    md = to_markdown(res)
    assert "same order as test" in md and "different order from test" in md and "**(chosen)**" in md


def test_final_rule_takes_the_cheaper_model_within_one_sd():
    import pandas as pd

    from xbd_damage.val_protocol import pick_final

    rows = [("post_only", 0.240, 1), ("post_only", 0.246, 9), ("post_only", 0.244, 8),
            ("early", 0.236, 7), ("early", 0.237, 1), ("early", 0.238, 8),
            ("siamese", 0.241, 1), ("siamese", 0.244, 7), ("siamese", 0.248, 2)]
    n = pd.DataFrame([{"model": m, "val": v, "epoch": e, "seed": i % 3} for i, (m, v, e) in enumerate(rows)])
    r = pick_final(n)
    # siamese is best (0.2443, sd 0.0035); post_only (0.2433) is within one sd and cheaper, early is not
    assert r["best"] == "siamese" and r["within_one_sd"] == ["post_only", "siamese"]
    assert r["choice"] == "post_only" and r["refit_epochs"] == 8
    assert "choice" not in pick_final(n[n.model != "early"])  # needs all three models
