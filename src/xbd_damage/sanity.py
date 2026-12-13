"""Sanity checks on finished runs before Phase 2 uses them (TECHNICAL_NOTES 31.4). numpy only.

    python -m xbd_damage.sanity --runs <runs dir> --prefix p1_ --out reports/results/phase1_sanity
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def check_run(run: Path, epochs: int = 12, swa_last: int = 4) -> list[str]:
    bad = []
    try:
        r = json.loads((run / "results.json").read_text())
    except Exception as e:  # noqa: BLE001
        return [f"results.json unreadable: {e}"]
    a = r.get("args", {})
    ep = [h["epoch"] for h in r.get("epochs_log", [])]
    if ep != list(range(1, epochs + 1)):
        bad.append(f"epochs logged {ep}")
    if a.get("swa_last") and (r.get("swa") or {}).get("epochs") != list(range(epochs - swa_last + 1, epochs + 1)):
        bad.append(f"SWA epochs {(r.get('swa') or {}).get('epochs')}")
    si = r.get("split_info", {})
    if a.get("val_disasters"):
        # split_info[split]["disasters"] is {disaster: buildings}
        if "hurricane-matthew" in si.get("train", {}).get("disasters", {}) or \
                sorted(si.get("val", {}).get("disasters", {})) != ["hurricane-matthew"]:
            bad.append("hurricane-matthew not cleanly in val only")
    for d in a.get("test_disasters", []):
        if d in si.get("train", {}).get("disasters", []) or d in si.get("val", {}).get("disasters", []):
            bad.append(f"test disaster {d} outside test")
    losses = []
    try:
        with open(run / "train_log.csv") as f:
            for row in csv.DictReader(f):
                losses.append(float(row["train_loss"]))
                for k in ("val_macro_f1", "val_tiles_macro_f1"):
                    if row.get(k) not in (None, "") and not math.isfinite(float(row[k])):
                        bad.append(f"{k} not finite in epoch {row['epoch']}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"train_log.csv unreadable: {e}")
    if losses and not all(math.isfinite(x) for x in losses):
        bad.append("NaN/inf train loss")
    elif len(losses) >= 2 and not losses[-1] < losses[0]:
        bad.append(f"train loss did not go down ({losses[0]:.3f} -> {losses[-1]:.3f})")
    for split in ("val", "test"):
        s = r.get(split)
        if not s:
            bad.append(f"no {split} scores")
            continue
        if not (0.10 <= s["macro_f1"] <= 0.60):
            bad.append(f"{split} macro-F1 {s['macro_f1']:.3f} outside [0.10, 0.60]")
    code = r.get("code") or {}
    if not code.get("src_sha256"):
        bad.append("no code record (run started before 10 Dec 20:30)")
    elif code.get("git_dirty") is not False or not code.get("git_commit"):
        bad.append(f"code not a clean git checkout (commit {code.get('git_commit')}, dirty {code.get('git_dirty')})")
    if r.get("val") and r.get("test"):
        for c, v in r["val"]["per_class"].items():
            if v["f1"] == 0 and r["test"]["per_class"][c]["f1"] == 0:
                bad.append(f"class {c} has F1 = 0 on Matthew and test")
        cm = np.array(r["val"]["confusion_matrix"])
        if cm.sum() and cm.sum(0).max() / cm.sum() > 0.95:
            bad.append("predicts one class for > 95% of Matthew buildings")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--prefix", default="p1_")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = sorted(p for p in Path(a.runs).glob(a.prefix + "*") if (p / "results.json").exists())
    out = {"runs": {}, "variants": {}, "code_versions": {}}
    groups = defaultdict(dict)
    for run in runs:
        out["runs"][run.name] = check_run(run, a.epochs)
        c = json.loads((run / "results.json").read_text()).get("code") or {}
        key = f"{c.get('git_commit')} / {str(c.get('src_sha256'))[:12]}"
        out["code_versions"].setdefault(key, []).append(run.name)
        m = re.match(r"(.+)_s(\d)$", run.name)
        r = json.loads((run / "results.json").read_text())
        if m:
            groups[m.group(1)][run.name] = r["val"]["macro_f1"]
    for g, v in groups.items():
        med = float(np.median(list(v.values())))
        far = {k: x for k, x in v.items() if abs(x - med) > 0.08}
        out["variants"][g] = {"n": len(v), "median_matthew": med, "outliers": far}
    L = ["# Sanity checks (TECHNICAL_NOTES 31.4-31.5)", "",
         f"Code versions (git commit / source hash): {len(out['code_versions'])}"
         + (" - all runs used the same code" if len(out["code_versions"]) == 1 else " - RUNS USED DIFFERENT CODE"), ""]
    for k, v in out["code_versions"].items():
        L.append(f"- {k}: {len(v)} runs")
    L += ["", "| run | problems |", "|---|---|"]
    for k, v in out["runs"].items():
        L.append(f"| {k} | {'; '.join(v) if v else 'ok'} |")
    L += ["", "| variant | seeds | median Matthew | seeds > 0.08 from median |", "|---|---|---|---|"]
    for g, v in out["variants"].items():
        L.append(f"| {g} | {v['n']} | {v['median_matthew']:.3f} | {', '.join(v['outliers']) or 'none'} |")
    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix(".json").write_text(json.dumps(out, indent=1))
    p.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
