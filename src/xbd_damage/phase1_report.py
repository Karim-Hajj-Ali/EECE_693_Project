"""Phase 1 tables (Matthew AND test) for the report - only after the Phase 2 decision is recorded.

    python -m xbd_damage.phase1_report --runs <runs dir> --decision reports/results/phase2_decision.json \
        --out reports/results/phase1_candidates

For every setting and variant: Matthew macro-F1 (SWA model, mean +- sd over seeds), test 4-class and
3-class macro-F1, damage-F1 (mean +- sd), the 3-seed ensemble on test, and the paired tile-bootstrap
95% CI of (variant ensemble - reference ensemble) on test. Support counts of the test classes are
listed, because the fires have only ~150 minor and ~100 major buildings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .decide import CANDIDATES  # noqa: E402
from .final_report import compare, dump, group, strip  # noqa: E402

LABEL = {"base": "base", "c2inv": "C2 inverse weights", "c1hz": "C1 hazard context", "c1hznp": "C1 no perimeters",
         "c96": "base 96 px (C3 ref)", "mask96": "C3 mask 96 px", "r50": "C4 ResNet-50"}


def runs_of(root: Path, v: str, k: str) -> list[Path]:
    return [root / f"p1_{v}_{k}_s{s}" for s in (0, 1, 2) if (root / f"p1_{v}_{k}_s{s}" / "results.json").exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--decision", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    dec = json.loads(Path(a.decision).read_text())  # must exist: tables only after the decision
    root, out = Path(a.runs), Path(a.out)
    res = {"decision_written": dec["written"], "settings": {}}
    L = ["# Phase 1 candidates: Matthew (used for the decision) and test (reported only)", "",
         f"Decision recorded {dec['written']} (reports/results/phase2_decision.md), before this table was made.",
         "All runs: 12 epochs, SWA of epochs 9-12, BN recomputed on training data, hurricane-matthew as validation.",
         "Test differences: paired tile bootstrap of the 3-seed ensembles (variant - reference), 1000 resamples.", ""]
    for k in ("michael", "fires"):
        rows = {}
        groups = {}
        for v in ["base", "c96"] + list(CANDIDATES):
            rr = runs_of(root, v, k)
            if not rr:
                continue
            g = group(rr)
            vals = [json.loads((r / "results.json").read_text()) for r in rr]
            mv = np.array([x["val"]["macro_f1"] for x in vals])
            sel = [x["swa"]["test_if_val_selected_epoch_DIAGNOSTIC"]["macro_f1"] for x in vals if x.get("swa")]
            tiles = [x["val_tiles"]["macro_f1"] for x in vals if "val_tiles" in x]
            groups[v] = g
            rows[v] = {"n": len(rr), "matthew_mean": float(mv.mean()), "matthew_sd": float(mv.std(ddof=1)) if len(mv) > 1 else 0.0,
                       "tile_val_mean": float(np.mean(tiles)) if tiles else None,
                       "test_seeds": g["seeds"], "test_ensemble": g["ensemble"],
                       "test_if_epoch_chosen_on_matthew_mean": float(np.mean(sel)) if sel else None}
        for v, ref in [(c, r) for c, r in CANDIDATES.items()]:
            if v in groups and ref in groups and len(groups[v]["runs"]) == len(groups[ref]["runs"]):
                rows[v]["vs_" + ref] = compare(groups[ref], groups[v])
        res["settings"][k] = rows
        e = dec["settings"][k]
        sup = next(iter(rows.values()))["test_ensemble"]["per_class"] if rows else {}
        L += [f"## {k} (choice on Matthew: **{e['choice']}**)", "",
              "Test support: " + ", ".join(f"{c} {sup[c]['support']}" for c in sup), "",
              "| variant | seeds | Matthew macro-F1 | test macro-F1 | test 3-class | test damage-F1 | ensemble macro-F1 | ensemble 3-class | ensemble - reference (95% CI) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for v, r in rows.items():
            t = r["test_seeds"]
            ci = ""
            for key in ("vs_base", "vs_c96"):
                if key in r:
                    b = r[key]["macro_f1"]
                    ci = f"{b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] vs {key[3:]}"
            L.append(f"| {LABEL[v]} | {r['n']} | {r['matthew_mean']:.3f} ± {r['matthew_sd']:.3f} | "
                     f"{t['macro_f1']['mean']:.3f} ± {t['macro_f1']['sd']:.3f} | {t['macro_f1_3class']['mean']:.3f} ± {t['macro_f1_3class']['sd']:.3f} | "
                     f"{t['damage_f1']['mean']:.3f} ± {t['damage_f1']['sd']:.3f} | {r['test_ensemble']['macro_f1']:.3f} | "
                     f"{r['test_ensemble']['macro_f1_3class']:.3f} | {ci} |")
        L += ["", "Per-class F1 of the ensembles (test):", "",
              "| variant | no-damage | minor | major | destroyed |", "|---|---|---|---|---|"]
        for v, r in rows.items():
            pc = r["test_ensemble"]["per_class"]
            L.append(f"| {LABEL[v]} | " + " | ".join(f"{pc[c]['f1']:.3f}" for c in pc) + " |")
        L.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    dump(res, out.with_suffix(".json"))
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    if a.fig:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, k in zip(axes, ("michael", "fires")):
            rows = res["settings"][k]
            names = list(rows)
            x = np.arange(len(names))
            ax.bar(x - 0.2, [rows[n]["matthew_mean"] for n in names], 0.38, yerr=[rows[n]["matthew_sd"] for n in names],
                   color="#7f8fa6", label="Matthew (decides)", capsize=3)
            ax.bar(x + 0.2, [rows[n]["test_seeds"]["macro_f1"]["mean"] for n in names], 0.38,
                   yerr=[rows[n]["test_seeds"]["macro_f1"]["sd"] for n in names], color="#2f6fb0", label="test (reported)", capsize=3)
            ax.set_xticks(x, [LABEL[n] for n in names], rotation=30, ha="right", fontsize=8)
            ax.set_title(k)
            ax.set_ylabel("macro-F1 (mean ± sd, 3 seeds)")
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(a.fig, dpi=150)
    print("\n".join(L))


if __name__ == "__main__":
    main()
