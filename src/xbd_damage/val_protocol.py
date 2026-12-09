"""Validation on a held-out disaster (hurricane-matthew) vs the old tile validation.

Reads the finished runs of the queue sets mval / mval_mask / nofloods_seeds (run_queue.ps1) and the
old 3-seed results in reports/results/seeds_<setting>.json, and answers:

  1. per model: Matthew val, tile val (recorded only), test with the epoch Matthew chose (the official
     number), test had the tiles chosen the epoch (diagnostic), and the old tile-validated runs;
  2. does each validation rank the MODELS the way the test does?
  3. across runs: rank correlation between each validation score and the test score;
  4. choosing the epoch inside the same run: Matthew vs tiles, scored on test;
  5. the footprint-mask runs and the no-floods seeds, when they exist;
  6. the final model per setting and its refit epochs (the rule fixed before the results).

Nothing here chooses anything: the test numbers are reported, the decisions are made on Matthew.
With 3 models and 9 runs per setting the rank statistics are weak evidence; the tables say how many
runs each number rests on.

Usage:
    python -m xbd_damage.val_protocol --runs D:\\xbd_work\\runs --out reports/results/val_protocol
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import three_class

MODELS = ["post_only", "early", "siamese"]
SETTINGS = ["michael", "fires"]
COLORS = {"post_only": "#257de0", "early": "#f47230", "siamese": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

RE_MVAL = re.compile(r"^(post_only|early|siamese)_mval_(michael|fires)_s(\d+)$")
RE_MASK = re.compile(r"^siamese_mval_(mask|c)(\d+)_(michael|fires)_s(\d+)$")
RE_NOFL = re.compile(r"^(post_only|siamese)_michael_nofloods_s(\d+)$")


def load_runs(runs_dir: Path) -> pd.DataFrame:
    rows = []
    for res in sorted(Path(runs_dir).glob("*/results.json")):
        name = res.parent.name
        m1, m2, m3 = RE_MVAL.match(name), RE_MASK.match(name), RE_NOFL.match(name)
        if not (m1 or m2 or m3):
            continue
        r = json.loads(res.read_text())
        row = {"run": name, "test": r["test"]["macro_f1"], "val": r.get("best_val_macro_f1"),
               "val_tiles": r.get("best_val_tiles_macro_f1"), "epoch": r.get("best_epoch"),
               "epoch_tiles": r.get("best_epoch_tiles"),
               "test_tile_selected": (r.get("test_tile_selected") or {}).get("macro_f1"),
               "minutes": r.get("train_seconds", 0) / 60, "gpu_util": r.get("gpu_util_mean")}
        # 3-class view (no / damaged / destroyed) and the test support, from the saved confusion matrix
        cm = r["test"].get("confusion_matrix")
        row["test_3class"] = three_class(cm)["macro_f1"] if cm else None
        row["support"] = {c: v["support"] for c, v in r["test"].get("per_class", {}).items()}
        if m1:
            row.update(kind="mval", model=m1[1], setting=m1[2], seed=int(m1[3]))
        elif m2:
            row.update(kind="mask", model=("siamese_mask" if m2[1] == "mask" else "siamese_c") + m2[2],
                       setting=m2[3], seed=int(m2[4]))
        else:
            row.update(kind="nofloods", model=m3[1], setting="michael", seed=int(m3[2]))
        rows.append(row)
    return pd.DataFrame(rows)


def load_old(results_dir: Path) -> pd.DataFrame:
    """Old protocol (tile validation, matthew in training), per seed, from reports/results/seeds_*.json."""
    rows = []
    for k in SETTINGS:
        f = Path(results_dir) / f"seeds_{k}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())["models"]
        for m in MODELS:
            if m not in d:
                continue
            s = d[m]["seeds"]
            for i, (t, v) in enumerate(zip(s["macro_f1"]["values"], s["val_macro_f1"]["values"])):
                rows.append({"model": m, "setting": k, "seed": i, "test": t, "val": v})
    return pd.DataFrame(rows)


def spearman(a, b) -> float:
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else float("nan")


def ms(x) -> str:
    x = pd.Series(x).dropna()
    if not len(x):
        return "-"
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}" if len(x) > 1 else f"{x.iloc[0]:.3f}"


def order(means: dict) -> str:
    return " > ".join(f"{m} ({v:.3f})" for m, v in sorted(means.items(), key=lambda kv: -kv[1]))


def analyse(new: pd.DataFrame, old: pd.DataFrame, nofloods_old: dict) -> dict:
    out: dict = {"settings": {}}
    mv = new[new.kind == "mval"] if len(new) else new
    for k in SETTINGS:
        n = mv[mv.setting == k] if len(mv) else mv
        o = old[old.setting == k] if len(old) else old
        per_model = {}
        for m in MODELS:
            a = n[n.model == m] if len(n) else n
            b = o[o.model == m] if len(o) else o
            if not len(a) and not len(b):
                continue
            per_model[m] = {
                "seeds_new": int(len(a)), "seeds_old": int(len(b)),
                "val_matthew": a["val"].tolist() if len(a) else [],
                "val_tiles": a["val_tiles"].tolist() if len(a) else [],
                "test": a["test"].tolist() if len(a) else [],
                "test_3class": a["test_3class"].dropna().tolist() if len(a) else [],
                "test_tile_selected": a["test_tile_selected"].tolist() if len(a) else [],
                "epochs": a["epoch"].tolist() if len(a) else [],
                "epochs_tiles": a["epoch_tiles"].tolist() if len(a) else [],
                "old_val_tiles": b["val"].tolist() if len(b) else [],
                "old_test": b["test"].tolist() if len(b) else [],
            }
        s = {"per_model": per_model}
        if len(n):
            s["test_support"] = n.iloc[0]["support"]
        full =[m for m, v in per_model.items() if v["seeds_new"] > 0]
        if len(full) >= 2:
            mean = lambda m, key: float(np.mean(per_model[m][key])) if per_model[m][key] else float("nan")
            s["ranking"] = {
                "test": order({m: mean(m, "test") for m in full}),
                "matthew_val": order({m: mean(m, "val_matthew") for m in full}),
                "tile_val": order({m: mean(m, "val_tiles") for m in full}),
            }
            rank = lambda key: [m for m, _ in sorted(((m, mean(m, key)) for m in full), key=lambda kv: -kv[1])]
            s["ranking_agrees_with_test"] = {"matthew_val": rank("val_matthew") == rank("test"),
                                             "tile_val": rank("val_tiles") == rank("test")}
            olds = [m for m, v in per_model.items() if v["seeds_old"] > 0]
            if len(olds) >= 2:
                om = lambda m, key: float(np.mean(per_model[m][key]))
                s["ranking_old"] = {"test": order({m: om(m, "old_test") for m in olds}),
                                    "tile_val": order({m: om(m, "old_val_tiles") for m in olds})}
        if len(n) >= 3:
            s["run_level_spearman"] = {
                "n_runs": int(len(n)),
                "matthew_val_vs_test": spearman(n["val"], n["test"]),
                "tile_val_vs_test": spearman(n["val_tiles"], n["test"]),
            }
        if len(o) >= 3:
            s["run_level_spearman_old"] = {"n_runs": int(len(o)), "tile_val_vs_test": spearman(o["val"], o["test"])}
        e = n.dropna(subset=["test_tile_selected"]) if len(n) else n
        if len(e):
            d = e["test"] - e["test_tile_selected"]
            s["epoch_choice"] = {
                "n_runs": int(len(e)), "same_epoch": int((e["epoch"] == e["epoch_tiles"]).sum()),
                "matthew_better": int((d > 1e-9).sum()), "tiles_better": int((d < -1e-9).sum()),
                "mean_test_gain_matthew_minus_tiles": float(d.mean()),
            }
        out["settings"][k] = s

    mk = new[new.kind == "mask"] if len(new) else new
    if len(mk):
        out["mask"] = {}
        for k in SETTINGS:
            g = mk[mk.setting == k]
            if not len(g):
                continue
            rows = {}
            for m in sorted(g.model.unique()):
                a = g[g.model == m].sort_values("seed")
                rows[m] = {"seeds": a.seed.tolist(), "val_matthew": a["val"].tolist(), "test": a["test"].tolist(),
                           "test_3class": a["test_3class"].dropna().tolist()}
            out["mask"][k] = rows

    nf = new[new.kind == "nofloods"] if len(new) else new
    if len(nf) or nofloods_old:
        base = old[(old.setting == "michael")] if len(old) else old
        res = {}
        for m in ("post_only", "siamese"):
            vals = dict(nofloods_old.get(m, {}))
            for _, r in nf[nf.model == m].iterrows() if len(nf) else []:
                vals[int(r.seed)] = float(r.test)
            b = {int(r.seed): float(r.test) for _, r in base[base.model == m].iterrows()} if len(base) else {}
            common = sorted(set(vals) & set(b))
            res[m] = {"nofloods_test": {str(s): v for s, v in sorted(vals.items())},
                      "with_floods_test": {str(s): v for s, v in sorted(b.items())},
                      "per_seed_diff": {str(s): vals[s] - b[s] for s in common},
                      "mean_diff": float(np.mean([vals[s] - b[s] for s in common])) if common else None}
        out["nofloods"] = res

    # final model per setting, by the rule fixed before any matthew result (EXPERIMENT_LOG R26, D6)
    out["refit"] = {}
    for k in SETTINGS:
        parts = [g[g.setting == k] for g in (mv, mk) if len(g)]
        if parts:
            out["refit"][k] = pick_final(pd.concat(parts))
    return out


def pick_final(n: pd.DataFrame) -> dict:
    """D6: the best mean matthew macro-F1 over the seeds; if a cheaper model is within one seed-sd of
    it, take the cheapest such model (post_only, then early, then siamese). Refit epochs = median of
    that model's matthew-chosen epochs in this setting. Only plain models compete; mask groups get
    their epochs listed for later."""
    epochs = {m: {"chosen_epochs": [int(e) for e in g.sort_values("seed")["epoch"]],
                  "median": float(np.median(g["epoch"]))} for m, g in n.groupby("model")}
    stats = {m: (float(g["val"].mean()), float(g["val"].std(ddof=1)) if len(g) > 1 else float("nan"), int(len(g)))
             for m, g in n.groupby("model") if m in MODELS}
    res = {"epochs": epochs, "matthew_val": {m: {"mean": a, "sd": b, "seeds": c} for m, (a, b, c) in stats.items()}}
    if len(stats) == len(MODELS) and min(c for _, _, c in stats.values()) >= 2:
        best = max(stats, key=lambda m: stats[m][0])
        close = [m for m in MODELS if stats[best][0] - stats[m][0] <= stats[best][1]]
        res.update(best=best, within_one_sd=close, choice=close[0], refit_epochs=int(round(epochs[close[0]]["median"])))
    return res


def to_markdown(res: dict) -> str:
    L = ["# Validation on hurricane-matthew vs tile validation", "",
         "New runs: matthew is the validation disaster and never trained on; the epoch is chosen on matthew. "
         "The old 10% val tiles are kept out of training and only **recorded**. Old runs: tile validation with "
         "matthew in training (reports/results/seeds_*.json). Test = michael or the two fires, never used to "
         "choose anything. Values are mean ± sd over seeds.", ""]
    for k, s in res["settings"].items():
        L += [f"## {k}", "",
              "| model | seeds new / old | matthew val | tile val (recorded) | **test** (epoch by matthew) | "
              "test, 3 classes | test if tiles chose the epoch | old: tile val | old: test | epochs chosen by matthew |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m, v in s["per_model"].items():
            L.append(f"| {m} | {v['seeds_new']} / {v['seeds_old']} | {ms(v['val_matthew'])} | {ms(v['val_tiles'])} | "
                     f"**{ms(v['test'])}** | {ms(v.get('test_3class', []))} | {ms(v['test_tile_selected'])} | "
                     f"{ms(v['old_val_tiles'])} | {ms(v['old_test'])} | "
                     f"{', '.join(str(int(e)) for e in v['epochs'] if e == e)} |")
        L.append("")
        if s.get("test_support"):
            sup = s["test_support"]
            L += [f"Test buildings per class: {', '.join(f'{c} {n}' for c, n in sup.items())}. "
                  "3 classes = no damage / damaged (minor + major) / destroyed, macro-F1 over the three.", ""]
        if "ranking" in s:
            a = s["ranking_agrees_with_test"]
            L += ["Model ranking (means over seeds):", "",
                  f"- test: {s['ranking']['test']}",
                  f"- matthew val: {s['ranking']['matthew_val']}  ({'same order as test' if a['matthew_val'] else 'different order from test'})",
                  f"- tile val (recorded): {s['ranking']['tile_val']}  ({'same order as test' if a['tile_val'] else 'different order from test'})"]
            if "ranking_old" in s:
                L += [f"- old runs, test: {s['ranking_old']['test']}",
                      f"- old runs, tile val: {s['ranking_old']['tile_val']}"]
            L.append("")
        if "run_level_spearman" in s:
            r = s["run_level_spearman"]
            L.append(f"Run level ({r['n_runs']} runs): Spearman(matthew val, test) = {r['matthew_val_vs_test']:+.2f}, "
                     f"Spearman(tile val, test) = {r['tile_val_vs_test']:+.2f}"
                     + (f"; old runs ({s['run_level_spearman_old']['n_runs']}): Spearman(tile val, test) = "
                        f"{s['run_level_spearman_old']['tile_val_vs_test']:+.2f}" if "run_level_spearman_old" in s else "")
                     + ".")
            L.append("")
        if "epoch_choice" in s:
            e = s["epoch_choice"]
            L.append(f"Choosing the epoch inside the same {e['n_runs']} runs: same epoch in {e['same_epoch']}, "
                     f"matthew's choice scores higher on test in {e['matthew_better']}, the tiles' in {e['tiles_better']}; "
                     f"mean test difference (matthew - tiles) {e['mean_test_gain_matthew_minus_tiles']:+.3f}.")
            L.append("")
    if "mask" in res:
        L += ["## Footprint mask (96 px crops, matthew validation)", "",
              "| setting | run group | seeds | matthew val | test | test, 3 classes |", "|---|---|---|---|---|---|"]
        for k, g in res["mask"].items():
            for m, v in g.items():
                L.append(f"| {k} | {m} | {len(v['seeds'])} | {ms(v['val_matthew'])} | {ms(v['test'])} | "
                         f"{ms(v.get('test_3class', []))} |")
        L += ["", "The decision (mask or not) is made on the matthew column; the size/crowding breakdown is "
              "in footprint_*.md.", ""]
    if "nofloods" in res:
        L += ["## No floods in training (old setup: tile validation, matthew in training), michael test", "",
              "| model | with floods (per seed) | without floods (per seed) | per-seed difference | mean difference |",
              "|---|---|---|---|---|"]
        for m, v in res["nofloods"].items():
            f = lambda d: ", ".join(f"s{s} {x:.3f}" for s, x in d.items()) or "-"
            md = f"{v['mean_diff']:+.3f}" if v["mean_diff"] is not None else "-"
            L.append(f"| {m} | {f(v['with_floods_test'])} | {f(v['nofloods_test'])} | "
                     f"{', '.join(f's{s} {x:+.3f}' for s, x in v['per_seed_diff'].items()) or '-'} | {md} |")
        L.append("")
    if res.get("refit"):
        L += ["## Final model and refit epochs (rule fixed before the results)", "",
              "Per setting: the best mean matthew macro-F1; if a cheaper model is within one seed-sd of it, the "
              "cheapest such model (post_only, then early, then siamese). Refit epochs = median of that model's "
              "matthew-chosen epochs in this setting. The refit trains on all training disasters, matthew included.", "",
              "| setting | model | matthew val | epochs chosen on matthew | median |", "|---|---|---|---|---|"]
        for k, r in res["refit"].items():
            for m, e in r["epochs"].items():
                v = r["matthew_val"].get(m)
                mv_ = f"{v['mean']:.3f} ± {v['sd']:.3f}" if v and v["sd"] == v["sd"] else "-"
                tag = " **(chosen)**" if r.get("choice") == m else ""
                L.append(f"| {k} | {m}{tag} | {mv_} | {', '.join(str(x) for x in e['chosen_epochs'])} | "
                         f"{e['median']:.0f} |")
        L.append("")
        for k, r in res["refit"].items():
            if "choice" in r:
                L.append(f"- {k}: best on matthew {r['best']}; within one sd: {', '.join(r['within_one_sd'])}; "
                         f"chosen **{r['choice']}**, refit {r['refit_epochs']} epochs.")
        L.append("")
    return "\n".join(L)


def plot(new: pd.DataFrame, path: Path) -> None:
    mv = new[new.kind == "mval"] if len(new) else new
    if len(mv) < 3:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, k in enumerate(SETTINGS):
        n = mv[mv.setting == k]
        for col, (key, label) in enumerate([("val", "matthew val macro-F1 (chooses)"),
                                            ("val_tiles", "tile val macro-F1 (recorded only)")]):
            ax = axes[row, col]
            for m in MODELS:
                a = n[n.model == m]
                ax.scatter(a[key], a["test"], s=60, color=COLORS[m], edgecolor="white", linewidth=2, label=m, zorder=3)
            if len(n) >= 3:
                ax.set_title(f"{k}: Spearman {spearman(n[key], n['test']):+.2f} ({len(n)} runs)", color=INK,
                             fontsize=10, loc="left")
            ax.set_xlabel(label, color=INK2)
            ax.set_ylabel("test macro-F1", color=INK2)
            ax.grid(color=GRID, lw=0.8, zorder=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.tick_params(colors=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=3, loc="upper right")
    fig.suptitle("Does the validation score predict the test score?", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--old", default="reports/results", help="folder with seeds_<setting>.json and nofloods_michael.json")
    ap.add_argument("--out", default="reports/results/val_protocol")
    ap.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()
    new = load_runs(Path(args.runs))
    old = load_old(Path(args.old))
    nofloods_old = {}
    f = Path(args.old) / "nofloods_michael.json"
    if f.exists():
        d = json.loads(f.read_text())["models"]
        for m in ("post_only", "siamese"):
            key = f"{m}_nofloods"
            if key in d:
                nofloods_old[m] = {i: v for i, v in enumerate(d[key]["seeds"]["macro_f1"]["values"])}
    res = analyse(new, old, nofloods_old)
    res["runs"] = new.to_dict(orient="records") if len(new) else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8")
    plot(new, Path(args.fig_dir) / "val_protocol.png")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
