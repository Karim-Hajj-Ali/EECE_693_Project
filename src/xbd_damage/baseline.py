"""Classical (no deep learning) baselines on hand-crafted pre/post change features.

These give the benchmark that deep models must beat, and run without a GPU or PyTorch.

Usage:
    python -m xbd_damage.baseline --shards data/crops --test-disasters hurricane-michael --out runs/baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import per_group, summarize
from .splits import split_mask
from .utils import load_shards, save_json, seed_everything


def _gray(x: np.ndarray) -> np.ndarray:
    return x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _edge_energy(g: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(g, axis=(1, 2))
    return np.sqrt(gx ** 2 + gy ** 2).mean(axis=(1, 2))


def extract_features(X: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
    """X: uint8 (N, 2, S, S, 3) -> float32 (N, F) features describing appearance and change.

    Works on ``chunk_size`` buildings at a time: a float32 copy of all crops at once would need
    ~100 KB per building (~8 GB for 85k buildings at S=64).
    """
    return np.concatenate([_chunk_features(X[i:i + chunk_size]) for i in range(0, len(X), chunk_size)])


def _chunk_features(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32) / 255.0
    pre, post = X[:, 0], X[:, 1]
    gpre, gpost = _gray(pre), _gray(post)
    diff = np.abs(post - pre)
    gdiff = np.abs(gpost - gpre)
    S = X.shape[2]
    c0, c1 = S // 4, S - S // 4
    centre = gdiff[:, c0:c1, c0:c1].mean(axis=(1, 2))
    border = (gdiff.sum(axis=(1, 2)) - gdiff[:, c0:c1, c0:c1].sum(axis=(1, 2))) / (S * S - (c1 - c0) ** 2)
    e_pre, e_post = _edge_energy(gpre), _edge_energy(gpost)
    flat_pre = gpre.reshape(len(X), -1)
    flat_post = gpost.reshape(len(X), -1)
    corr = np.array([np.corrcoef(a, b)[0, 1] if a.std() > 1e-6 and b.std() > 1e-6 else 1.0
                     for a, b in zip(flat_pre, flat_post)], dtype=np.float32)
    hist_post = np.stack([np.histogram(g, bins=8, range=(0, 1))[0] / g.size for g in flat_post])
    feats = [
        pre.mean((1, 2)), pre.std((1, 2)), post.mean((1, 2)), post.std((1, 2)),
        diff.mean((1, 2)), diff.std((1, 2)),
        gdiff.mean((1, 2))[:, None], gdiff.max((1, 2))[:, None], centre[:, None], border[:, None],
        e_pre[:, None], e_post[:, None], (e_post / (e_pre + 1e-6))[:, None], corr[:, None], hist_post,
    ]
    return np.concatenate(feats, axis=1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", default="data/crops")
    ap.add_argument("--test-disasters", nargs="+", required=True, help="held-out (unseen) disasters")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/baseline")
    args = ap.parse_args()
    seed_everything(args.seed)

    data = load_shards(args.shards)
    masks = {s: split_mask(data["disaster"], data["tile_id"], s, args.test_disasters,
                           args.val_frac, args.seed) for s in ("train", "val", "test")}
    feats = extract_features(data["X"])
    y = data["y"]
    print({s: int(m.sum()) for s, m in masks.items()})

    models = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logreg_features": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=2000, class_weight="balanced")),
        "gbdt_features": HistGradientBoostingClassifier(max_iter=200, class_weight="balanced",
                                                        random_state=args.seed),
    }
    results = {"test_disasters": args.test_disasters, "models": {}}
    for name, clf in models.items():
        clf.fit(feats[masks["train"]], y[masks["train"]])
        res = {}
        for split in ("val", "test"):
            m = masks[split]
            if m.sum() == 0:
                continue
            pred = clf.predict(feats[m])
            res[split] = summarize(y[m], pred)
            if split == "test":
                res["test_per_disaster"] = per_group(y[m], pred, data["disaster"][m])
        results["models"][name] = res
        t = res.get("test", {})
        print(f"{name:18s} test macro-F1={t.get('macro_f1', float('nan')):.3f} "
              f"damage-F1={t.get('damage_f1', float('nan')):.3f} acc={t.get('accuracy', float('nan')):.3f}")
    save_json(results, Path(args.out) / "results.json")


if __name__ == "__main__":
    main()
