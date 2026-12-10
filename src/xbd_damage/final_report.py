"""Metrics, 3-seed ensembles, TTA and paired tile-bootstrap CIs from saved test probabilities
(numpy only; the probabilities come from train.py / xbd_damage.tta_eval).

Used for the Phase 1 tables and the Phase 3 final evaluation (TECHNICAL_NOTES 31). Every number is
computed from the per-building probabilities, so the same code scores single seeds, ensembles and
ensembles + TTA.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .labels import DAMAGE_CLASSES
from .metrics import ece, summarize

KEYS = ("macro_f1", "damage_f1", "accuracy", "ordinal_mae", "macro_f1_3class")


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    s = summarize(y, probs.argmax(1))
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1)
    return {"n": s["n"], "macro_f1": s["macro_f1"], "damage_f1": s["damage_f1"], "accuracy": s["accuracy"],
            "ordinal_mae": s["ordinal_mae"], "macro_f1_3class": s["three_class"]["macro_f1"],
            "ece": ece(probs, y), "nll": float(-np.log(p).mean()),
            "per_class": {c: {"f1": s["per_class"][c]["f1"], "support": s["per_class"][c]["support"]}
                          for c in DAMAGE_CLASSES},
            "three_class": s["three_class"]["per_class"], "confusion_matrix": s["confusion_matrix"]}


def load_probs(run: Path, kind: str = "plain") -> dict:
    """kind: plain (train.py's test pass), tta, plain_mask_zero, tta_mask_zero."""
    run = Path(run)
    if kind == "plain" and not (run / "test_probs_tta.npz").exists():
        z = np.load(run / "test_predictions.npz")
        return {"probs": z["probs"], "y": z["y"], "tile_id": z["tile_id"], "uid": z["uid"],
                "disaster": z["disaster"], "area": z["area"]}
    z = np.load(run / "test_probs_tta.npz")
    return {"probs": z["probs_" + kind], "y": z["y"], "tile_id": z["tile_id"], "uid": z["uid"],
            "disaster": z["disaster"], "area": z["area"]}


def group(runs: list[Path], kind: str = "plain") -> dict:
    """Per-seed metrics (mean +- sd) and the ensemble (mean of the seeds' probabilities)."""
    zs = [load_probs(r, kind) for r in runs]
    for z in zs[1:]:
        if not (np.array_equal(z["uid"], zs[0]["uid"]) and np.array_equal(z["y"], zs[0]["y"])):
            raise ValueError("seeds were not scored on the same buildings in the same order")
    per = [metrics(z["probs"], z["y"]) for z in zs]
    agg = {}
    for k in KEYS + ("ece",):
        v = np.array([m[k] for m in per])
        agg[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    ens = np.mean([z["probs"] for z in zs], 0)
    return {"runs": [Path(r).name for r in runs], "kind": kind, "seeds": agg, "per_seed": per,
            "ensemble": metrics(ens, zs[0]["y"]), "_probs": ens, "_y": zs[0]["y"], "_tile": zs[0]["tile_id"],
            "_uid": zs[0]["uid"], "_area": zs[0]["area"], "_disaster": zs[0]["disaster"]}


def _m3(y, p):
    s = summarize(y, p)
    return {"macro_f1": s["macro_f1"], "damage_f1": s["damage_f1"], "accuracy": s["accuracy"],
            "macro_f1_3class": s["three_class"]["macro_f1"]}


def paired_bootstrap(y, pred_a, pred_b, tiles, n_boot: int = 1000, seed: int = 0) -> dict:
    """metric(b) - metric(a) on the same buildings, resampling whole tiles (95% percentile CI)."""
    y, pred_a, pred_b, tiles = map(np.asarray, (y, pred_a, pred_b, tiles))
    uniq, inv = np.unique(tiles, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(inv))]
    members = [order[starts[g]:starts[g + 1]] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    keys = ("macro_f1", "damage_f1", "accuracy", "macro_f1_3class")
    diffs = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(uniq), len(uniq))])
        a, b = _m3(y[idx], pred_a[idx]), _m3(y[idx], pred_b[idx])
        for k in keys:
            diffs[k].append(b[k] - a[k])
    fa, fb = _m3(y, pred_a), _m3(y, pred_b)
    out = {"n_boot": n_boot, "n_tiles": int(len(uniq))}
    for k in keys:
        v = np.asarray(diffs[k])
        out[k] = {"diff": fb[k] - fa[k], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                  "share_b_better": float((v > 0).mean())}
    return out


def compare(a: dict, b: dict, n_boot: int = 1000) -> dict:
    """b - a on the ensembles (same test buildings required)."""
    if not np.array_equal(a["_uid"], b["_uid"]):
        raise ValueError("groups scored on different buildings")
    return paired_bootstrap(a["_y"], a["_probs"].argmax(1), b["_probs"].argmax(1), a["_tile"], n_boot)


def strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def dump(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
