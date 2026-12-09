"""No-floods test, per seed: does dropping the 3 flood events help major damage on michael?

The progress report blamed the floods for the major-damage failure, so the number that matters is
major-damage F1, not only macro-F1. For each seed this compares <model>_michael_s<seed> (with floods)
and <model>_michael_nofloods_s<seed> on the same michael test set, with the paired tile bootstrap
(compare.paired_bootstrap for macro-F1, the same resampling for major-damage F1).

Usage (from the repo root):
    python scripts/nofloods_major_f1.py
writes reports/results/nofloods_seeds.{json,md}
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "src")
from xbd_damage.compare import paired_bootstrap  # noqa: E402
from xbd_damage.metrics import summarize, three_class  # noqa: E402

R, OUT = Path("runs"), Path("reports/results/nofloods_seeds")


def major_boot(y, pa, pb, groups, n_boot=1000, seed=0):
    uniq, inv = np.unique(groups, return_inverse=True)
    mem = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = np.concatenate([mem[k] for k in rng.integers(0, len(uniq), len(uniq))])
        d.append(summarize(y[idx], pb[idx])["per_class"]["major-damage"]["f1"]
                 - summarize(y[idx], pa[idx])["per_class"]["major-damage"]["f1"])
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def one(s):
    return {"macro": s["macro_f1"], "minor": s["per_class"]["minor-damage"]["f1"],
            "major": s["per_class"]["major-damage"]["f1"], "macro_3class": three_class(s["confusion_matrix"])["macro_f1"]}


def main():
    out = {}
    for m in ("post_only", "siamese"):
        for s in (0, 1, 2):
            za = np.load(R / f"{m}_michael_s{s}" / "test_predictions.npz")
            zb = np.load(R / f"{m}_michael_nofloods_s{s}" / "test_predictions.npz")
            assert (za["uid"] == zb["uid"]).all()
            y, pa, pb, g = za["y"], za["probs"].argmax(1), zb["probs"].argmax(1), za["tile_id"]
            a, b = one(summarize(y, pa)), one(summarize(y, pb))
            boot = paired_bootstrap(y, pa, pb, g)
            out[f"{m}_s{s}"] = {"with_floods": a, "without_floods": b,
                                "macro_diff": boot["macro_f1"]["diff"], "macro_ci95": boot["macro_f1"]["ci95"],
                                "major_diff": b["major"] - a["major"], "major_ci95": major_boot(y, pa, pb, g),
                                "predicted_major": [int((pa == 2).sum()), int((pb == 2).sum())]}
    L = ["# No floods in training: per seed, michael test (old setup, tile validation)", "",
         "Paired tile bootstrap, 1000 resamples, without floods minus with floods.", "",
         "| run | macro-F1 with / without | diff [95% CI] | major F1 with / without | diff [95% CI] | "
         "minor F1 with / without | 3 classes with / without | buildings predicted major |",
         "|---|---|---|---|---|---|---|---|"]
    for k, r in out.items():
        a, b = r["with_floods"], r["without_floods"]
        L.append(f"| {k} | {a['macro']:.3f} / {b['macro']:.3f} | {r['macro_diff']:+.3f} [{r['macro_ci95'][0]:+.3f}, "
                 f"{r['macro_ci95'][1]:+.3f}] | {a['major']:.3f} / {b['major']:.3f} | {r['major_diff']:+.3f} "
                 f"[{r['major_ci95'][0]:+.3f}, {r['major_ci95'][1]:+.3f}] | {a['minor']:.3f} / {b['minor']:.3f} | "
                 f"{a['macro_3class']:.3f} / {b['macro_3class']:.3f} | {r['predicted_major'][0]} / {r['predicted_major'][1]} |")
    L += ["", "| model | metric | with floods (mean ± sd) | without floods | mean diff |", "|---|---|---|---|---|"]
    for m in ("post_only", "siamese"):
        for key in ("macro", "major", "minor", "macro_3class"):
            w = [out[f"{m}_s{s}"]["with_floods"][key] for s in range(3)]
            o = [out[f"{m}_s{s}"]["without_floods"][key] for s in range(3)]
            L.append(f"| {m} | {key} | {np.mean(w):.3f} ± {np.std(w, ddof=1):.3f} | {np.mean(o):.3f} ± "
                     f"{np.std(o, ddof=1):.3f} | {np.mean(o) - np.mean(w):+.3f} |")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.with_suffix(".json").write_text(json.dumps(out, indent=1))
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
