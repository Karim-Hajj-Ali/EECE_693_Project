"""Steps 2-3 of the experts track (TECHNICAL_NOTES 31.17 / 31.19): mixtures of models scored on Matthew
(decision, 31.2 rule) and on the Michael test (report only, paired tile bootstrap).

    python scripts/experts_decide.py --runs <runs dir> --out reports/results/experts_steps23.json

Per seed s: G_s = s1_ref96_michael_s{s}, E_s = s2_wind_michael_s{s}, F_s = s3_early_michael_s{s}.
Each mixture is the mean of its members' class probabilities.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from xbd_damage.final_report import metrics, paired_bootstrap  # noqa: E402
from xbd_damage.metrics import summarize  # noqa: E402

NAMES = {"G": "s1_ref96_michael_s{}", "E": "s2_wind_michael_s{}", "F": "s3_early_michael_s{}"}


def load(runs: Path, kind: str, key: str, s: int):
    f = runs / NAMES[key].format(s) / ("val_predictions.npz" if kind == "val" else "test_predictions.npz")
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files}


def mix(runs, kind, members):
    """members: list of (key, seed). Returns mean probs, y, uid, tile (or None if a run is missing)."""
    zs = [load(runs, kind, k, s) for k, s in members]
    if any(z is None for z in zs):
        return None
    for z in zs[1:]:
        assert np.array_equal(z["uid"], zs[0]["uid"]) and np.array_equal(z["y"], zs[0]["y"])
    return np.mean([z["probs"] for z in zs], 0), zs[0]["y"], zs[0]["uid"], zs[0]["tile_id"]


def rule(cand, ref):
    c, r = np.array(cand), np.array(ref)
    diff, margin = c.mean() - r.mean(), max(c.std(ddof=1), r.std(ddof=1))
    above = int((c > r.mean()).sum())
    return {"candidate": c.tolist(), "reference": r.tolist(), "cand_mean": float(c.mean()), "ref_mean": float(r.mean()),
            "diff": float(diff), "margin": float(margin), "seeds_above": above, "kept": bool(diff > margin and above >= 2)}


def comparison(runs, cand_members, ref_members):
    """cand_members(s) / ref_members(s) -> member lists for seed s."""
    val_c, val_r = [], []
    for s in range(3):
        mc, mr = mix(runs, "val", cand_members(s)), mix(runs, "val", ref_members(s))
        if mc is None or mr is None:
            return None
        val_c.append(summarize(mc[1], mc[0].argmax(1))["macro_f1"])
        val_r.append(summarize(mr[1], mr[0].argmax(1))["macro_f1"])
    out = {"matthew": rule(val_c, val_r)}
    # test: 3-seed ensembles of the mixtures
    tc = [mix(runs, "test", cand_members(s)) for s in range(3)]
    tr = [mix(runs, "test", ref_members(s)) for s in range(3)]
    pc, pr = np.mean([t[0] for t in tc], 0), np.mean([t[0] for t in tr], 0)
    y, tiles = tc[0][1], tc[0][3]
    out["test_candidate"], out["test_reference"] = metrics(pc, y), metrics(pr, y)
    out["test_bootstrap_cand_minus_ref"] = paired_bootstrap(y, pr.argmax(1), pc.argmax(1), tiles, 1000)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    nxt = lambda s, k=1: (s + k) % 3  # noqa: E731
    res = {
        "step2_wind_expert": comparison(runs, lambda s: [("G", s), ("E", s)], lambda s: [("G", s), ("G", nxt(s))]),
        "step3a_early_alone": comparison(runs, lambda s: [("F", s)], lambda s: [("G", s)]),
        "step3b_after_plus_before_after": comparison(runs, lambda s: [("G", s), ("F", s)],
                                                     lambda s: [("G", s), ("G", nxt(s))]),
    }
    s2, s3b = res["step2_wind_expert"], res["step3b_after_plus_before_after"]
    if s2 and s3b and s2["matthew"]["kept"] and s3b["matthew"]["kept"]:
        res["step3c_full_mixture"] = comparison(runs, lambda s: [("G", s), ("F", s), ("E", s)],
                                                lambda s: [("G", s), ("G", nxt(s)), ("G", nxt(s, 2))])
    else:
        res["step3c_full_mixture"] = "not run (needs step 2 and 3b kept, TECHNICAL_NOTES 31.19)"
    Path(a.out).write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    for k, v in res.items():
        if isinstance(v, dict):
            m, b = v["matthew"], v["test_bootstrap_cand_minus_ref"]["macro_f1"]
            print(f"{k}: Matthew {m['cand_mean']:.4f} vs {m['ref_mean']:.4f} (diff {m['diff']:+.4f}, margin "
                  f"{m['margin']:.4f}, {m['seeds_above']}/3) -> {'KEPT' if m['kept'] else 'not kept'} | test "
                  f"{v['test_candidate']['macro_f1']:.4f} vs {v['test_reference']['macro_f1']:.4f} "
                  f"diff {b['diff']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]")
        else:
            print(k, ":", v if v else "runs missing")


if __name__ == "__main__":
    main()
