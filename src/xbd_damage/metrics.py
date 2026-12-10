"""Evaluation metrics for 4-class ordinal building damage classification."""

from __future__ import annotations

import numpy as np

from .labels import DAMAGE_CLASSES

K = len(DAMAGE_CLASSES)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int = K) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_prf(cm: np.ndarray):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return prec, rec, f1


def harmonic_mean(values: np.ndarray, eps: float = 1e-9) -> float:
    values = np.asarray(values, dtype=float)
    if np.any(values <= 0):
        return 0.0
    return float(len(values) / np.sum(1.0 / (values + eps)))


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics given ground-truth building footprints.

    - ``damage_f1``: harmonic mean of the per-class F1 scores (xView2 damage score,
      here computed on given footprints, i.e. without the localisation term).
    - ``macro_f1``: arithmetic mean of per-class F1.
    - ``ordinal_mae``: mean |true - pred| on the 0..3 damage scale (errors by 3 hurt more than by 1).

    Both F1 averages only use classes that occur in ``y_true`` (listed in ``scored_classes``): a class
    with no test buildings has F1 = 0 by construction and would otherwise drag the score down (or zero
    the harmonic mean) for something the model cannot be tested on. Wrong predictions *into* such a
    class still count, because they lower the recall of the class the building really belongs to.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred)
    prec, rec, f1 = per_class_prf(cm)
    present = cm.sum(1) > 0
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else float("nan"),
        "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
        "damage_f1": harmonic_mean(f1[present]) if present.any() else float("nan"),
        "scored_classes": [DAMAGE_CLASSES[i] for i in range(K) if present[i]],
        "ordinal_mae": float(np.abs(y_true - y_pred).mean()) if len(y_true) else float("nan"),
        "per_class": {
            DAMAGE_CLASSES[i]: {"precision": float(prec[i]), "recall": float(rec[i]),
                                "f1": float(f1[i]), "support": int(cm[i].sum())}
            for i in range(K)
        },
        "confusion_matrix": cm.tolist(),
        "three_class": three_class_view(cm) if len(y_true) else None,
    }


THREE_CLASSES = ("no-damage", "damaged", "destroyed")


def three_class(cm) -> dict:
    """The 4-class confusion matrix (rows = true) collapsed to no damage / damaged (minor + major) /
    destroyed. Reported next to the 4-class score where minor and major have very few test buildings
    (the fires: about 160 minor and 115 major), so one or two buildings don't swing the whole score.
    Same rule as ``summarize``: classes with no test buildings are left out of the average."""
    cm = np.asarray(cm)
    groups = [[0], [1, 2], [3]]
    c3 = np.array([[cm[np.ix_(a, b)].sum() for b in groups] for a in groups])
    _, _, f1 = per_class_prf(c3)
    present = c3.sum(1) > 0
    return {"macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
            "f1": {c: float(f1[i]) for i, c in enumerate(THREE_CLASSES)},
            "support": {c: int(c3[i].sum()) for i, c in enumerate(THREE_CLASSES)},
            "accuracy": float(np.trace(c3) / c3.sum()) if c3.sum() else float("nan")}


def three_class_view(cm) -> dict:
    """``three_class`` in the per_class layout of ``summarize`` (stored in results.json as "three_class")."""
    t = three_class(cm)
    c3 = np.array(cm)
    groups = [[0], [1, 2], [3]]
    c3 = np.array([[c3[np.ix_(a, b)].sum() for b in groups] for a in groups])
    return {"macro_f1": t["macro_f1"],
            "per_class": {c: {"f1": t["f1"][c], "support": t["support"][c]} for c in THREE_CLASSES},
            "confusion_matrix": c3.tolist()}


def ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error of the top-class confidence (equal-width bins)."""
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            e += sel.mean() * abs((pred[sel] == y_true[sel]).mean() - conf[sel].mean())
    return float(e)


def per_group(y_true, y_pred, groups) -> dict:
    """``summarize`` for each unique value in ``groups`` (e.g. per disaster)."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    return {str(g): summarize(y_true[groups == g], y_pred[groups == g]) for g in np.unique(groups)}
