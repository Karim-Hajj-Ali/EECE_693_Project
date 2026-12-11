"""Phase 2 decision rule (TECHNICAL_NOTES 31.2) on made-up Matthew scores."""

import json

from xbd_damage.decide import decide


def _run(root, name, val, test=0.9):
    d = root / name
    d.mkdir(parents=True)
    d.joinpath("results.json").write_text(json.dumps({
        "args": {"val_disasters": ["hurricane-matthew"]},
        "split_info": {"train": {"disasters": ["a", "b"]}},
        "val": {"macro_f1": val}, "test": {"macro_f1": test}}))


def test_keep_rule_and_perimeter_rule(tmp_path):
    for k in ("michael", "fires"):
        for s, v in enumerate((0.25, 0.26, 0.24)):
            _run(tmp_path, f"p1_base_{k}_s{s}", v)
        for s, v in enumerate((0.30, 0.31, 0.29)):      # clearly better -> kept
            _run(tmp_path, f"p1_c2inv_{k}_s{s}", v)
        for s, v in enumerate((0.27, 0.22, 0.30)):      # better mean, large sd -> not kept
            _run(tmp_path, f"p1_r50_{k}_s{s}", v)
    for s, v in enumerate((0.33, 0.34, 0.32)):
        _run(tmp_path, f"p1_c1hz_fires_s{s}", v)
        _run(tmp_path, f"p1_c1hznp_fires_s{s}", v - 0.01)
    _run(tmp_path, "p1_c1hz_michael_s0", 0.9)           # one seed only -> not kept
    d = decide(tmp_path)
    m, f = d["settings"]["michael"], d["settings"]["fires"]
    assert m["kept"] == ["c2inv"] and m["choice"] == "c2inv"
    assert not m["candidates"]["r50"]["kept"] and not m["candidates"]["c1hz"]["kept"]
    assert m["candidates"]["mask96"]["verdict"] == "not run"
    assert set(f["kept"]) == {"c2inv", "c1hznp"}       # c1hz replaced by the no-perimeter version
    assert f["choice"] is None and "combination" in f   # combination has to be trained first
    for s, v in enumerate((0.40, 0.41, 0.39)):
        _run(tmp_path, f"p2_combo_fires_s{s}", v)
    assert decide(tmp_path)["settings"]["fires"]["choice"] == "combo:c2inv+c1hznp"


def test_never_reads_test_numbers(tmp_path):
    for s in range(3):
        _run(tmp_path, f"p1_base_michael_s{s}", 0.25 + s / 100, test=0.0)
        _run(tmp_path, f"p1_c2inv_michael_s{s}", 0.25 + s / 100, test=1.0)
    assert decide(tmp_path)["settings"]["michael"]["choice"] == "base"


def test_second_group_is_compared_with_its_own_base(tmp_path):
    for k in ("michael", "fires"):
        for s, v in enumerate((0.25, 0.26, 0.24)):
            _run(tmp_path, f"p1_base_{k}_s{s}", v)
        for s, v in enumerate((0.20, 0.21, 0.19)):       # base rerun on the new commit is lower here
            _run(tmp_path, f"p1b_base_{k}_s{s}", v)
        for s, v in enumerate((0.25, 0.26, 0.24)):       # beats p1b_base, equals p1_base
            _run(tmp_path, f"p1b_c5focal_{k}_s{s}", v)
    d = decide(tmp_path)["settings"]["michael"]
    assert d["candidates"]["c5focal"]["reference"] == "b:base" and d["candidates"]["c5focal"]["kept"]
