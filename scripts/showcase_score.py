"""Showcase full-data Michael model (TECHNICAL_NOTES 31.21): score the refit generalist + wind expert.

    python scripts/showcase_score.py --runs <xbd_work\\runs> --out reports/results/showcase_michael.json

P = mean over s of (0.5 TTA(G_s) + 0.5 TTA(E_s)), G = f_gen96_michael_s*, E = f_wind96_michael_s*.
Reported whatever its value; it never replaces the official 0.405 or T2 0.470. Paired tile bootstrap
against the official p3_final_michael ensemble + TTA and against T2 (t2_c6ord_michael, ensemble + TTA),
after aligning buildings by uid (the runs used different crop sets).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xbd_damage.final_report import metrics, paired_bootstrap  # noqa: E402


def load(runs, pattern, s):
    z = np.load(Path(runs) / pattern.format(s) / "test_probs_tta.npz")
    return {"p": z["probs_tta"], "y": z["y"], "uid": z["uid"].astype(str), "tile": z["tile_id"].astype(str)}


def ens(runs, pattern):
    zs = [load(runs, pattern, s) for s in range(3)]
    for z in zs[1:]:
        assert np.array_equal(z["uid"], zs[0]["uid"]) and np.array_equal(z["y"], zs[0]["y"])
    return np.mean([z["p"] for z in zs], 0), zs[0]


def align(ref_uid, uid):
    """index into uid so that uid[idx] == ref_uid (all of ref_uid must be present)."""
    order = np.argsort(uid)
    pos = np.searchsorted(uid[order], ref_uid)
    assert (pos < len(uid)).all() and (uid[order][pos] == ref_uid).all(), "uid sets differ"
    return order[pos]


def score(runs, gen, wind, official, t2):
    pg, zg = ens(runs, gen)
    pe, ze = ens(runs, wind)
    assert np.array_equal(zg["uid"], ze["uid"])
    p = 0.5 * pg + 0.5 * pe
    y, uid, tile = zg["y"], zg["uid"], zg["tile"]
    out = {"n": int(len(y)), "showcase": metrics(p, y), "generalist_alone": metrics(pg, y)}
    for name, pat in (("vs_official_p3_final", official), ("vs_t2", t2)):
        try:
            pr, zr = ens(runs, pat)
        except FileNotFoundError as e:
            out[name] = f"missing: {e}"
            continue
        if len(zr["uid"]) != len(uid):
            out[name] = f"different building count {len(zr['uid'])} vs {len(uid)}"
            continue
        idx = align(uid, zr["uid"])
        assert np.array_equal(zr["y"][idx], y), "labels differ after uid alignment"
        out[name] = {"reference_macro_f1": metrics(pr[idx], y)["macro_f1"],
                     "bootstrap_showcase_minus_ref": paired_bootstrap(y, pr[idx].argmax(1), p.argmax(1), tile)}
    return out


def _selftest(tmp):
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 4, n)
    uid = np.array([f"b{i}" for i in range(n)])
    perm = rng.permutation(n)
    for pat, shuffle in (("g_s{}", False), ("w_s{}", False), ("o_s{}", True)):
        for s in range(3):
            d = Path(tmp) / pat.format(s)
            d.mkdir(parents=True)
            p = rng.dirichlet(np.ones(4), n)
            p[np.arange(n), y] += 0.6
            p /= p.sum(1, keepdims=True)
            idx = perm if shuffle else np.arange(n)
            np.savez(d / "test_probs_tta.npz", probs_tta=p[idx], y=y[idx], uid=uid[idx], tile_id=(np.arange(n) // 10)[idx])
    r = score(tmp, "g_s{}", "w_s{}", "o_s{}", "missing_s{}")
    assert r["n"] == n and 0 <= r["showcase"]["macro_f1"] <= 1
    assert isinstance(r["vs_official_p3_final"], dict) and r["vs_t2"].startswith("missing")
    print("selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--out")
    ap.add_argument("--gen", default="f_gen96_michael_s{}")
    ap.add_argument("--wind", default="f_wind96_michael_s{}")
    ap.add_argument("--official", default="p3_final_michael_s{}")
    ap.add_argument("--t2", default="t2_c6ord_michael_s{}")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            _selftest(t)
        sys.exit(0)
    res = score(a.runs, a.gen, a.wind, a.official, a.t2)
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    s, g = res["showcase"], res["generalist_alone"]
    print(f"showcase (G+E, ens+TTA): macro-F1 {s['macro_f1']:.4f}, 3-class {s['macro_f1_3class']:.4f}; generalist alone {g['macro_f1']:.4f}")
    print("per class:", {c: (round(v['f1'], 3), v['support']) for c, v in s["per_class"].items()})
    for k in ("vs_official_p3_final", "vs_t2"):
        v = res[k]
        if isinstance(v, dict):
            b = v["bootstrap_showcase_minus_ref"]["macro_f1"]
            print(f"{k}: ref {v['reference_macro_f1']:.4f}, diff {b['diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
        else:
            print(k, v)
    print("wrote", a.out)
