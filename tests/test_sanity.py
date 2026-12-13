"""Sanity checks on finished runs (TECHNICAL_NOTES 31.4-31.5), numpy only."""

import json

from xbd_damage.sanity import check_run


def _run(tmp_path, val_dis=None, loss=(0.6, 0.3), val=0.25, test=0.35, dirty=False):
    d = tmp_path / "r"
    d.mkdir()
    pc = {c: {"f1": 0.3, "support": 10} for c in ("no-damage", "minor-damage", "major-damage", "destroyed")}
    cm = [[5, 2, 2, 1]] * 4
    d.joinpath("results.json").write_text(json.dumps({
        "args": {"val_disasters": ["hurricane-matthew"], "swa_last": 4, "test_disasters": ["hurricane-michael"]},
        "epochs_log": [{"epoch": e} for e in range(1, 13)], "swa": {"epochs": [9, 10, 11, 12]},
        "split_info": {"train": {"disasters": {"a": 5}}, "val": {"disasters": val_dis or {"hurricane-matthew": 9}},
                       "test": {"disasters": {"hurricane-michael": 9}}},
        "code": {"src_sha256": "x" * 64, "git_commit": "abc", "git_dirty": dirty},
        "val": {"macro_f1": val, "per_class": pc, "confusion_matrix": cm},
        "test": {"macro_f1": test, "per_class": pc, "confusion_matrix": cm}}))
    d.joinpath("train_log.csv").write_text("epoch,train_loss,val_macro_f1\n" + "".join(
        f"{i + 1},{x},0.25\n" for i, x in enumerate(loss)))
    return d


def test_clean_run_passes(tmp_path):
    assert check_run(_run(tmp_path)) == []


def test_problems_are_flagged(tmp_path):
    bad = check_run(_run(tmp_path, val_dis={"hurricane-matthew": 9, "x": 1}, loss=(0.3, float("nan")),
                         val=0.7, dirty=True))
    text = " ".join(bad)
    assert "matthew" in text and "NaN" in text and "outside" in text and "clean git" in text
