"""Combine several training seeds per model into one set of final numbers.

For every model (a group of run directories, one per seed) this writes:
  * mean and standard deviation over seeds of every test metric (and the validation macro-F1),
  * the scores of the seed ensemble (average of the seeds' softmax outputs),
  * calibration of the ensemble: expected calibration error (ECE), negative log-likelihood, Brier score,
    and a reliability diagram,
  * a risk-coverage curve: if the model only keeps the buildings it is most confident about and sends
    the rest to a human analyst, how good is it on the ones it keeps?
  * a paired tile-level bootstrap between models (on the ensembles), plus the per-seed differences.

No GPU needed, it only reads results.json and test_predictions.npz.

Usage:
    python -m xbd_damage.aggregate --name michael \
        --group post_only=runs/post_only_michael_s* early=runs/early_michael_s* siamese=runs/siamese_michael_s* \
        --baseline reports/results/baseline_michael.json --pairs post_only:early post_only:siamese \
        --out reports/results/seeds_michael --fig-dir reports/figures
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .compare import paired_bootstrap
from .evaluate import plot_confusion
from .labels import DAMAGE_CLASSES
from .metrics import confusion_matrix, summarize
from .utils import save_json

SCALARS = ("macro_f1", "damage_f1", "accuracy", "ordinal_mae")
SHORT = ["no", "minor", "major", "destroyed"]


# ----------------------------------------------------------------------------------------- calibration
def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Standard top-label ECE: bin by confidence, average |accuracy - confidence| weighted by bin size."""
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(probs: np.ndarray, y: np.ndarray, n_bins: int = 10):
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    mids, accs, confs, counts = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        mids.append((lo + hi) / 2)
        counts.append(int(m.sum()))
        accs.append(float(correct[m].mean()) if m.any() else np.nan)
        confs.append(float(conf[m].mean()) if m.any() else np.nan)
    return {"bin_mid": mids, "accuracy": accs, "confidence": confs, "count": counts}


def nll_and_brier(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1)
    onehot = np.eye(probs.shape[1])[y]
    return float(-np.log(p).mean()), float(((probs - onehot) ** 2).sum(1).mean())


def risk_coverage(probs: np.ndarray, y: np.ndarray, coverages=None) -> dict:
    """Keep the `c` most confident fraction of buildings, score the model on those only.

    Also reports how many truly damaged buildings end up in the deferred (human) pile, since a
    triage tool is only useful if the hard, damaged cases are the ones it hands over.
    """
    coverages = np.round(np.arange(0.1, 1.0001, 0.05), 2) if coverages is None else np.asarray(coverages)
    order = np.argsort(-probs.max(1), kind="stable")
    pred = probs.argmax(1)
    out = {"coverage": [], "macro_f1": [], "accuracy": [], "damaged_share_of_deferred": []}
    for c in coverages:
        k = max(int(round(c * len(y))), 1)
        keep, defer = order[:k], order[k:]
        s = summarize(y[keep], pred[keep])
        out["coverage"].append(float(c))
        out["macro_f1"].append(s["macro_f1"])
        out["accuracy"].append(s["accuracy"])
        out["damaged_share_of_deferred"].append(float((y[defer] > 0).mean()) if len(defer) else float("nan"))
    return out


# ----------------------------------------------------------------------------------------- loading
def load_group(pattern: str) -> list[Path]:
    runs = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "results.json").exists())
    if not runs:
        raise SystemExit(f"no finished runs match {pattern!r}")
    return runs


def seed_summary(runs: list[Path]) -> dict:
    res = [json.loads((r / "results.json").read_text()) for r in runs]
    out = {"runs": [str(r) for r in runs], "n_seeds": len(runs)}

    def agg(vals):
        vals = np.asarray(vals, dtype=float)
        sd = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        return {"mean": float(vals.mean()), "std": sd, "values": vals.tolist()}

    for k in SCALARS:
        out[k] = agg([r["test"][k] for r in res])
    for c in DAMAGE_CLASSES:
        out[f"f1_{c}"] = agg([r["test"]["per_class"][c]["f1"] for r in res])
        out[f"recall_{c}"] = agg([r["test"]["per_class"][c]["recall"] for r in res])
    out["val_macro_f1"] = agg([r["best_val_macro_f1"] for r in res])
    out["train_minutes"] = agg([r["train_seconds"] / 60 for r in res])
    return out


def ensemble(runs: list[Path]):
    zs = [np.load(r / "test_predictions.npz") for r in runs]
    ref = zs[0]
    for z in zs[1:]:
        if not (np.array_equal(z["uid"], ref["uid"]) and np.array_equal(z["y"], ref["y"])):
            raise SystemExit("seeds were not evaluated on the same buildings in the same order")
    probs = np.mean([z["probs"] for z in zs], axis=0)
    return probs, ref["y"], ref["tile_id"], ref["disaster"], [z["probs"] for z in zs]


# ----------------------------------------------------------------------------------------- figures
def plot_seed_bars(summ: dict, baseline: dict | None, title: str, path: Path) -> None:
    names = list(summ)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 2]})
    ax = axes[0]
    x = np.arange(len(names))
    means = [summ[n]["seeds"]["macro_f1"]["mean"] for n in names]
    sds = [summ[n]["seeds"]["macro_f1"]["std"] for n in names]
    ax.bar(x, means, yerr=sds, capsize=5, color="#4C72B0", label="mean of seeds")
    for i, n in enumerate(names):
        vals = summ[n]["seeds"]["macro_f1"]["values"]
        ax.scatter([i] * len(vals), vals, color="black", s=12, zorder=3)
        ax.scatter([i], [summ[n]["ensemble"]["macro_f1"]], marker="*", s=120, color="#DD8452", zorder=4)
    if baseline:
        ax.axhline(baseline["gbdt_features"]["macro_f1"], ls="--", color="grey", lw=1)
        ax.text(len(names) - 0.5, baseline["gbdt_features"]["macro_f1"], " GBDT", va="bottom", ha="right",
                fontsize=8, color="grey")
    ax.set_xticks(x, names)
    ax.set_ylabel("test macro-F1 (unseen disaster)")
    ax.set_title("Macro-F1: bars = mean ± sd, dots = seeds, star = ensemble", fontsize=9)

    ax = axes[1]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        m = [summ[n]["seeds"][f"f1_{c}"]["mean"] for c in DAMAGE_CLASSES]
        s = [summ[n]["seeds"][f"f1_{c}"]["std"] for c in DAMAGE_CLASSES]
        ax.bar(np.arange(4) + (i - (len(names) - 1) / 2) * w, m, w, yerr=s, capsize=3, label=n)
    ax.set_xticks(np.arange(4), DAMAGE_CLASSES)
    ax.set_ylabel("test F1")
    ax.set_title("Per-class F1 (mean ± sd over seeds)", fontsize=9)
    ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(curves: dict, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="perfect calibration")
    for n, c in curves.items():
        ok = np.asarray(c["count"]) > 20
        ax.plot(np.asarray(c["confidence"])[ok], np.asarray(c["accuracy"])[ok], marker="o", ms=3, label=n)
    ax.set_xlabel("confidence (top-class probability)")
    ax.set_ylabel("accuracy")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_risk_coverage(curves: dict, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for n, c in curves.items():
        axes[0].plot(c["coverage"], c["macro_f1"], marker="o", ms=3, label=n)
        axes[1].plot(c["coverage"], c["damaged_share_of_deferred"], marker="o", ms=3, label=n)
    axes[0].set_xlabel("coverage (share of buildings the model decides)")
    axes[0].set_ylabel("macro-F1 on the kept buildings")
    axes[1].set_xlabel("coverage")
    axes[1].set_ylabel("share of deferred buildings that are damaged")
    axes[0].set_title("Accuracy if the least confident are sent to a human", fontsize=9)
    axes[1].set_title("Does the model defer the damaged buildings?", fontsize=9)
    for ax in axes:
        ax.invert_xaxis()
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ensemble_confusions(cms: dict, title: str, path: Path) -> None:
    n = len(cms)
    fig, axes = plt.subplots(1, n, figsize=(4.3 * n, 4))
    axes = np.atleast_1d(axes)
    for ax, (name, cm) in zip(axes, cms.items()):
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(4), SHORT)
        ax.set_yticks(range(4), SHORT)
        ax.set_xlabel("predicted")
        ax.set_title(name)
    axes[0].set_ylabel("true")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------------- main
def fmt(d: dict, digits: int = 3) -> str:
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="setting name used in titles and file names, e.g. michael")
    ap.add_argument("--group", nargs="+", required=True, help="model=glob of run dirs (one per seed)")
    ap.add_argument("--baseline", default=None, help="baseline results.json (adds GBDT etc. to the table)")
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b pairs to bootstrap (b - a)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True, help="output prefix for .json and .md")
    ap.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()

    groups = {g.split("=", 1)[0]: load_group(g.split("=", 1)[1]) for g in args.group}
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    baseline = None
    if args.baseline:
        baseline = {k: v["test"] for k, v in json.loads(Path(args.baseline).read_text())["models"].items()}

    summ, ens_preds, rel, rc, cms = {}, {}, {}, {}, {}
    for name, runs in groups.items():
        probs, y, tiles, disaster, per_seed = ensemble(runs)
        pred = probs.argmax(1)
        es = summarize(y, pred)
        nll, brier = nll_and_brier(probs, y)
        seed_ece = [expected_calibration_error(p, y) for p in per_seed]
        summ[name] = {
            "seeds": seed_summary(runs),
            "ensemble": {**{k: es[k] for k in SCALARS},
                         **{f"f1_{c}": es["per_class"][c]["f1"] for c in DAMAGE_CLASSES},
                         "confusion_matrix": es["confusion_matrix"]},
            "calibration": {"ece_ensemble": expected_calibration_error(probs, y), "nll_ensemble": nll,
                            "brier_ensemble": brier, "ece_seeds": seed_ece,
                            "mean_confidence": float(probs.max(1).mean())},
        }
        rel[name] = reliability_curve(probs, y)
        rc[name] = risk_coverage(probs, y)
        summ[name]["risk_coverage"] = rc[name]
        summ[name]["reliability"] = rel[name]
        ens_preds[name] = (y, pred, tiles, [p.argmax(1) for p in per_seed])
        cms[name] = confusion_matrix(y, pred)
        print(f"{name:10s} seeds={len(runs)} macro-F1 {fmt(summ[name]['seeds']['macro_f1'], 4)} "
              f"| ensemble {es['macro_f1']:.4f} | ECE {summ[name]['calibration']['ece_ensemble']:.3f}")

    boot = {}
    for pair in args.pairs:
        a, b = pair.split(":")
        ya, pa, ta, sa = ens_preds[a]
        yb, pb, _, sb = ens_preds[b]
        r = paired_bootstrap(ya, pa, pb, ta, args.n_boot)
        r["per_seed_macro_f1_diff"] = [summarize(ya, q)["macro_f1"] - summarize(ya, p)["macro_f1"]
                                       for p, q in zip(sa, sb)]
        boot[f"{b} - {a}"] = r
        print(f"{b} - {a} (ensembles): macro-F1 {r['macro_f1']['diff']:+.4f} "
              f"[{r['macro_f1']['ci95'][0]:+.4f}, {r['macro_f1']['ci95'][1]:+.4f}], "
              f"per seed {', '.join(f'{d:+.3f}' for d in r['per_seed_macro_f1_diff'])}")

    title = f"Held-out: {args.name}"
    plot_seed_bars(summ, baseline, title, fig_dir / f"seeds_{args.name}_bars.png")
    plot_reliability(rel, f"Reliability of the seed ensembles ({args.name})", fig_dir / f"seeds_{args.name}_reliability.png")
    plot_risk_coverage(rc, title, fig_dir / f"seeds_{args.name}_risk_coverage.png")
    plot_ensemble_confusions(cms, f"Seed-ensemble confusion matrices, rows normalised ({args.name})",
                             fig_dir / f"seeds_{args.name}_confusion.png")

    # markdown table for the report / experiment log
    head = ("| model | seeds | val macro-F1 | test macro-F1 | damage-F1 | accuracy | ordinal MAE | "
            "F1 no / minor / major / destroyed | ensemble macro-F1 | ECE (ens.) |")
    md = [head, "|" + "---|" * 10]
    if baseline:
        for k in ("majority_class", "gbdt_features"):
            if k in baseline:
                t = baseline[k]
                md.append(f"| {k} | - | - | {t['macro_f1']:.3f} | {t['damage_f1']:.3f} | {t['accuracy']:.3f} | "
                          f"{t['ordinal_mae']:.3f} | " + " / ".join(f"{t['per_class'][c]['f1']:.3f}" for c in DAMAGE_CLASSES)
                          + " | - | - |")
    for n, s in summ.items():
        sd = s["seeds"]
        md.append(f"| {n} | {sd['n_seeds']} | {fmt(sd['val_macro_f1'])} | {fmt(sd['macro_f1'])} | {fmt(sd['damage_f1'])} | "
                  f"{fmt(sd['accuracy'])} | {fmt(sd['ordinal_mae'])} | "
                  + " / ".join(f"{sd[f'f1_{c}']['mean']:.3f}" for c in DAMAGE_CLASSES)
                  + f" | {s['ensemble']['macro_f1']:.3f} | {s['calibration']['ece_ensemble']:.3f} |")
    if boot:
        md += ["", "| difference (ensembles) | macro-F1 [95% CI] | damage-F1 [95% CI] | accuracy [95% CI] | per-seed macro-F1 diffs |",
               "|---|---|---|---|---|"]
        for k, r in boot.items():
            cells = [f"{r[m]['diff']:+.3f} [{r[m]['ci95'][0]:+.3f}, {r[m]['ci95'][1]:+.3f}]"
                     for m in ("macro_f1", "damage_f1", "accuracy")]
            md.append(f"| {k} | " + " | ".join(cells) + " | "
                      + ", ".join(f"{d:+.3f}" for d in r["per_seed_macro_f1_diff"]) + " |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json({"setting": args.name, "models": summ, "bootstrap": boot}, out.with_suffix(".json"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
