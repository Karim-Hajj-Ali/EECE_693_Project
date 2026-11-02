"""Compare finished runs: one table of test metrics, plus a paired tile-level bootstrap between deep models.

Usage:
    python -m xbd_damage.compare --baseline runs/baseline/results.json \
        --runs post_only=runs/post_only early=runs/early siamese=runs/siamese \
        --pairs post_only:early post_only:siamese --out reports/results/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .labels import DAMAGE_CLASSES
from .metrics import summarize
from .utils import save_json

COLUMNS = ["model", "macro_f1", "damage_f1", "accuracy", "ordinal_mae"] + [f"f1_{c}" for c in DAMAGE_CLASSES]


def table_row(name: str, test: dict) -> dict:
    row = {"model": name}
    row.update({k: test[k] for k in ("macro_f1", "damage_f1", "accuracy", "ordinal_mae")})
    row.update({f"f1_{c}": test["per_class"][c]["f1"] for c in DAMAGE_CLASSES})
    return row


def paired_bootstrap(y, pred_a, pred_b, groups, n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap of metric(b) - metric(a) on the same test set, resampling whole groups (tiles).

    Buildings on one tile share imagery and damage, so resampling single buildings would understate
    the uncertainty.
    """
    y, pred_a, pred_b, groups = map(np.asarray, (y, pred_a, pred_b, groups))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    diffs = {k: [] for k in ("macro_f1", "damage_f1", "accuracy")}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        sa, sb = summarize(y[idx], pred_a[idx]), summarize(y[idx], pred_b[idx])
        for k in diffs:
            diffs[k].append(sb[k] - sa[k])
    full_a, full_b = summarize(y, pred_a), summarize(y, pred_b)
    out = {"n_boot": n_boot, "n_groups": int(len(uniq))}
    for k, v in diffs.items():
        v = np.asarray(v)
        out[k] = {"diff": full_b[k] - full_a[k], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                  "frac_b_better": float((v > 0).mean())}
    return out


def _load_preds(run: Path):
    z = np.load(run / "test_predictions.npz")
    return z["y"], z["probs"].argmax(1), z["tile_id"], z["uid"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", default=None, help="results.json from xbd_damage.baseline")
    ap.add_argument("--runs", nargs="*", default=[], help="name=run_dir for xbd_damage.train runs")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b pairs to bootstrap (b - a)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True, help="output prefix (writes .csv, .md, _bootstrap.json)")
    args = ap.parse_args()

    rows = []
    if args.baseline:
        for name, res in json.loads(Path(args.baseline).read_text())["models"].items():
            rows.append(table_row(name, res["test"]))
    runs = dict(r.split("=", 1) for r in args.runs)
    for name, d in runs.items():
        rows.append(table_row(name, json.loads((Path(d) / "results.json").read_text())["test"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    md += ["| " + " | ".join(r["model"] if c == "model" else f"{r[c]:.4f}" for c in COLUMNS) + " |" for r in rows]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    boot = {}
    for pair in args.pairs:
        a, b = pair.split(":")
        ya, pa, ta, ua = _load_preds(Path(runs[a]))
        yb, pb, _, ub = _load_preds(Path(runs[b]))
        if not (np.array_equal(ua, ub) and np.array_equal(ya, yb)):
            raise SystemExit(f"{a} and {b} were not evaluated on the same buildings in the same order")
        boot[f"{b} - {a}"] = r = paired_bootstrap(ya, pa, pb, ta, args.n_boot)
        print(f"{b} - {a}: " + ", ".join(f"{k} {r[k]['diff']:+.4f} [{r[k]['ci95'][0]:+.4f}, {r[k]['ci95'][1]:+.4f}]"
                                         for k in ("macro_f1", "damage_f1", "accuracy")))
    if boot:
        save_json(boot, out.parent / f"{out.name}_bootstrap.json")


if __name__ == "__main__":
    main()
