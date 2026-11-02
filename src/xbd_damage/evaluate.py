"""Post-hoc error analysis of a finished run (needs test_predictions.npz; no PyTorch required).

Produces: confusion matrices, per-disaster F1, F1 by building size, and a gallery of the most
confident mistakes (pre/post crops side by side).

Usage:
    python -m xbd_damage.evaluate --run runs/siamese --shards data/crops --out reports/siamese
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .labels import DAMAGE_CLASSES
from .metrics import confusion_matrix, per_class_prf, summarize
from .utils import load_shards, save_json


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(4), DAMAGE_CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(4), DAMAGE_CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def f1_by_area(y, pred, area, path: Path) -> dict:
    edges = np.quantile(area, [0, 0.25, 0.5, 0.75, 1.0])
    bins = np.clip(np.searchsorted(edges, area, side="right") - 1, 0, 3)
    labels, scores, accs, counts, class_f1 = [], [], [], [], []
    for b in range(4):
        m = bins == b
        labels.append(f"Q{b + 1}\n{edges[b]:.0f}-{edges[b + 1]:.0f}px²")
        counts.append(np.bincount(y[m], minlength=4).tolist())  # class mix differs by size
        if m.sum() == 0:
            scores.append(0.0), accs.append(0.0), class_f1.append([0.0] * 4)
            continue
        s = summarize(y[m], pred[m])
        scores.append(s["macro_f1"])
        accs.append(float((y[m] == pred[m]).mean()))
        class_f1.append([s["per_class"][c]["f1"] for c in DAMAGE_CLASSES])
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - 0.2, scores, 0.4, label="macro-F1")
    ax.bar(x + 0.2, accs, 0.4, label="accuracy")
    ax.set_xticks(x, labels)
    ax.set_title("Performance by building size quartile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"quartile_edges": edges.tolist(), "macro_f1": scores, "accuracy": accs,
            "class_counts": counts, "per_class_f1": class_f1}


def most_confident_errors(probs: np.ndarray, y: np.ndarray, k: int = 12) -> np.ndarray:
    """Indices of the k wrong predictions with the highest predicted-class probability."""
    pred = probs.argmax(1)
    wrong = np.flatnonzero(pred != y)
    return wrong[np.argsort(-probs[wrong, pred[wrong]], kind="stable")][:k]


def error_gallery(shards: str, pred_npz, path: Path, k: int = 12) -> None:
    probs, y = pred_npz["probs"], pred_npz["y"]
    pred = probs.argmax(1)
    wrong = most_confident_errors(probs, y, k)
    if len(wrong) == 0:
        return
    data = load_shards(shards, sorted(set(pred_npz["disaster"].tolist())))
    key = {(t, u): i for i, (t, u) in enumerate(zip(data["tile_id"], data["uid"]))}
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows * 2, cols, figsize=(2.1 * cols, 2.3 * rows * 2), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for n, w in enumerate(wrong):
        idx = key.get((pred_npz["tile_id"][w], pred_npz["uid"][w]))
        if idx is None:
            continue
        r, c = divmod(n, cols)
        axes[2 * r, c].imshow(data["X"][idx, 0])
        axes[2 * r + 1, c].imshow(data["X"][idx, 1])
        axes[2 * r, c].set_title(f"true: {DAMAGE_CLASSES[y[w]]}", fontsize=7)
        axes[2 * r + 1, c].set_title(f"pred: {DAMAGE_CLASSES[pred[w]]} ({probs[w, pred[w]]:.2f})", fontsize=7)
    fig.suptitle("Most confident errors (top: pre, bottom: post)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="run directory containing test_predictions.npz")
    ap.add_argument("--shards", default=None, help="crop shards (enables the error gallery)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(run / "test_predictions.npz")
    y, probs = z["y"], z["probs"]
    pred = probs.argmax(1)

    cm = confusion_matrix(y, pred)
    plot_confusion(cm, out / "confusion_matrix.png", f"Unseen disasters (n={len(y)})")
    report = {"overall": summarize(y, pred), "by_area": f1_by_area(y, pred, z["area"], out / "f1_by_area.png")}

    per_disaster = {}
    fig, ax = plt.subplots(figsize=(6, 3.5))
    names = sorted(set(z["disaster"].tolist()))
    vals = []
    for d in names:
        m = z["disaster"] == d
        per_disaster[d] = summarize(y[m], pred[m])
        vals.append(per_disaster[d]["macro_f1"])
        plot_confusion(confusion_matrix(y[m], pred[m]), out / f"confusion_{d}.png", d)
    ax.barh(names, vals)
    ax.set_xlabel("macro-F1")
    ax.set_title("Per held-out disaster")
    fig.tight_layout()
    fig.savefig(out / "per_disaster_f1.png", dpi=150)
    plt.close(fig)
    report["per_disaster"] = per_disaster

    # adjacent-class confusion: how much of the error is "off by one level"?
    err = pred != y
    report["errors"] = {"n_errors": int(err.sum()),
                        "frac_off_by_one": float((np.abs(pred - y)[err] == 1).mean()) if err.any() else 0.0,
                        "most_confident": [
                            {"uid": str(z["uid"][i]), "tile_id": str(z["tile_id"][i]),
                             "true": DAMAGE_CLASSES[y[i]], "pred": DAMAGE_CLASSES[pred[i]],
                             "prob": float(probs[i, pred[i]]), "area": float(z["area"][i])}
                            for i in most_confident_errors(probs, y)]}
    if args.shards:
        error_gallery(args.shards, z, out / "error_gallery.png")
    save_json(report, out / "analysis.json")
    print("wrote", out, "| off-by-one share of errors:", round(report["errors"]["frac_off_by_one"], 3))


if __name__ == "__main__":
    main()
