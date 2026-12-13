"""Neighbour context v1 (TECHNICAL_NOTES 31.23): decide lambda on Matthew, then (report only) score the test.

    python scripts/neighbour_decide.py --runs <xbd_work\\runs> --setting fires --out reports/results/neighbours_v1_fires_decision.json

Step 1 (decision, Matthew only): for each seed of the Matthew-held-out models, macro-F1 of the smoothed
val probabilities for lambda in {0, 0.1, 0.2, 0.3, 0.5}; lambda* = best mean; rule 31.2 vs lambda = 0.
Step 2 (only with --test, after the decision is written down): 3-seed ensemble of the same models on the
test, lambda* (or 0.1 if not kept) vs 0, paired tile bootstrap. With --final, also the final models' TTA
probabilities (smoothing each model before averaging), as 31.23 prescribes when the rule keeps lambda*.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neighbour_smooth import smooth  # noqa: E402
from xbd_damage.final_report import metrics, paired_bootstrap  # noqa: E402
from xbd_damage.metrics import summarize  # noqa: E402

MODELS = {"michael": "s1_ref96_michael_s{}", "fires": "p1b_base_fires_s{}"}
FINAL = {"michael": "p3_final_michael_s{}", "fires": "p3_final_fires_s{}"}
GRID = (0.1, 0.2, 0.3, 0.5)


def tiles_of(z):
    t = z["tile_id"].astype(str)
    if "disaster" in z.files:  # make tile ids unique across the two fire disasters
        t = np.char.add(np.char.add(z["disaster"].astype(str), "/"), t)
    return t


def rule(cand, ref):
    c, r = np.array(cand), np.array(ref)
    diff, margin = c.mean() - r.mean(), max(c.std(ddof=1), r.std(ddof=1))
    above = int((c > r.mean()).sum())
    return {"diff": float(diff), "margin": float(margin), "seeds_above": above,
            "kept": bool(diff > margin and above >= 2)}


def decide(runs: Path, setting: str) -> dict:
    per = {lam: [] for lam in (0.0,) + GRID}
    for s in range(3):
        z = np.load(runs / MODELS[setting].format(s) / "val_predictions.npz")
        t = tiles_of(z)
        for lam in per:
            per[lam].append(summarize(z["y"], smooth(z["probs"], t, lam).argmax(1))["macro_f1"])
    means = {lam: float(np.mean(v)) for lam, v in per.items()}
    lam_star = max(GRID, key=lambda l: means[l])
    out = {"setting": setting, "models": MODELS[setting].format("*"),
           "grid": {str(l): per[l] for l in GRID}, "base": per[0.0],
           "means": {str(l): m for l, m in means.items()}, "lam_star": lam_star}
    out.update(rule(per[lam_star], per[0.0]))
    return out


def ensemble(runs, pattern, fname, key, lam):
    zs = [np.load(runs / pattern.format(s) / fname) for s in range(3)]
    for z in zs[1:]:
        assert np.array_equal(z["uid"], zs[0]["uid"]) and np.array_equal(z["y"], zs[0]["y"])
    t = tiles_of(zs[0])
    return np.mean([smooth(z[key], t, lam) for z in zs], 0), zs[0]["y"], t


def test_report(runs, pattern, fname, key, lam):
    p0, y, t = ensemble(runs, pattern, fname, key, 0.0)
    p1, _, _ = ensemble(runs, pattern, fname, key, lam)
    m0, m1 = metrics(p0, y), metrics(p1, y)
    cls = lambda p: summarize(y, p.argmax(1))  # noqa: E731
    return {"lambda": lam, "macro_f1_0": m0["macro_f1"], "macro_f1_lam": m1["macro_f1"],
            "per_class_f1_0": cls(p0)["per_class"], "per_class_f1_lam": cls(p1)["per_class"],
            "bootstrap": paired_bootstrap(y, p0.argmax(1), p1.argmax(1), t)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--setting", choices=list(MODELS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true", help="only after the Matthew decision is written down")
    ap.add_argument("--final", action="store_true", help="also the final models (only if kept)")
    a = ap.parse_args()
    runs = Path(a.runs)
    res = decide(runs, a.setting)
    print(json.dumps({k: res[k] for k in ("means", "lam_star", "diff", "margin", "seeds_above", "kept")}, indent=1))
    if a.test:
        lam = res["lam_star"] if res["kept"] else 0.1
        res["test_selection_models"] = test_report(runs, MODELS[a.setting], "test_predictions.npz", "probs", lam)
        print("test (selection models, ensemble, no TTA):", json.dumps(res["test_selection_models"], default=str)[:400])
        if a.final:
            res["test_final_models"] = test_report(runs, FINAL[a.setting], "test_probs_tta.npz", "probs_tta", lam)
            print("test (final models, ensemble + TTA):", json.dumps(res["test_final_models"], default=str)[:400])
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print("wrote", a.out)
