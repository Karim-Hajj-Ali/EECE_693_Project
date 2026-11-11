"""Where do the models break in practice? Test performance split by acquisition conditions.

Joins the seed-ensemble test predictions with the per-building metadata in data/index.csv
(off-nadir angle of the post image, days between pre and post, sun elevation, building size, and
whether the crop runs off the tile edge so part of it is black padding) and scores each group,
with a tile-level bootstrap interval so small groups are not over-read.

Usage:
    python -m xbd_damage.failure_analysis --index data/index.csv \
        --group siamese=runs/siamese_michael_s? post_only=runs/post_only_michael_s? \
        --name michael --out reports/results/failures_michael --fig-dir reports/figures
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import summarize
from .utils import save_json

TILE = 1024
CONTEXT = 1.5
MIN_SIDE = 32.0


def edge_fraction(df: pd.DataFrame) -> np.ndarray:
    """Share of each building's crop window that lies outside the 1024 px tile (= black padding)."""
    cx, cy = (df.x0 + df.x1) / 2, (df.y0 + df.y1) / 2
    side = np.maximum(np.maximum(df.x1 - df.x0, df.y1 - df.y0) * CONTEXT, MIN_SIDE)
    x0, x1, y0, y1 = cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2
    inside_w = np.clip(np.minimum(x1, TILE) - np.maximum(x0, 0), 0, None)
    inside_h = np.clip(np.minimum(y1, TILE) - np.maximum(y0, 0), 0, None)
    return (1 - inside_w * inside_h / side**2).to_numpy()


def ensemble_predictions(pattern: str) -> pd.DataFrame:
    zs = [np.load(Path(r) / "test_predictions.npz") for r in sorted(glob.glob(pattern))
          if (Path(r) / "test_predictions.npz").exists()]
    if not zs:
        raise SystemExit(f"no predictions for {pattern}")
    probs = np.mean([z["probs"] for z in zs], axis=0)
    return pd.DataFrame({"tile_id": zs[0]["tile_id"], "uid": zs[0]["uid"], "y": zs[0]["y"],
                         "pred": probs.argmax(1), "conf": probs.max(1), "n_seeds": len(zs)})


def boot_ci(g: pd.DataFrame, metric: str, n_boot: int = 300, seed: int = 0) -> tuple[float, float]:
    tiles = g.tile_id.unique()
    if len(tiles) < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    by_tile = {t: idx for t, idx in g.groupby("tile_id").indices.items()}
    y, p = g.y.to_numpy(), g.pred.to_numpy()
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([by_tile[t] for t in rng.choice(tiles, len(tiles))])
        s = summarize(y[idx], p[idx])
        vals.append(s[metric])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def group_scores(df: pd.DataFrame, col: str, bins=None, labels=None, unit: str = "") -> list[dict]:
    """Score each group. With bins: quantile-style bins. Without: one group per distinct value
    (used for acquisition metadata, which only takes 2 or 3 values inside one test disaster)."""
    out = []
    if bins is None:
        # group on the rounded value, so 22.3 and 22.4 days end up in the same "22 days" row
        cut = df[col].round().map(lambda v: f"{v:.0f}{unit}" if pd.notna(v) else None)
        labels = [f"{v:.0f}{unit}" for v in sorted(df[col].dropna().round().unique())]
    else:
        cut = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
    for lab in labels:
        g = df[cut == lab]
        if len(g) < 50:
            continue
        s = summarize(g.y.to_numpy(), g.pred.to_numpy())
        lo, hi = boot_ci(g, "accuracy")
        out.append({"group": str(lab), "n": int(len(g)), "n_tiles": int(g.tile_id.nunique()),
                    "accuracy": s["accuracy"], "acc_ci95": [lo, hi], "macro_f1": s["macro_f1"],
                    "damaged_share": float((g.y > 0).mean()),
                    "missed_damage": float((g.pred[g.y > 0] == 0).mean()) if (g.y > 0).any() else float("nan"),
                    "false_alarm": float((g.pred[g.y == 0] > 0).mean()) if (g.y == 0).any() else float("nan")})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--group", nargs="+", required=True, help="model=glob of run dirs (seed ensemble)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()

    meta = pd.read_csv(args.index)
    meta["edge_frac"] = edge_fraction(meta)
    keep = ["tile_id", "uid", "disaster", "area", "off_nadir_post", "off_nadir_pre", "days_between", "sun_elev_post", "edge_frac"]
    res, frames = {}, {}
    for g in args.group:
        name, pat = g.split("=", 1)
        df = ensemble_predictions(pat).merge(meta[keep], on=["tile_id", "uid"], how="left", validate="one_to_one")
        frames[name] = df
        q = df.area.quantile([0, 0.25, 0.5, 0.75, 1]).to_numpy()
        res[name] = {
            "n_seeds": int(df.n_seeds.iloc[0]),
            "edge": group_scores(df, "edge_frac", [-0.01, 0.0001, 0.25, 1.0], ["fully inside", "<25% padding", ">=25% padding"]),
            "area": group_scores(df, "area", q, ["Q1 smallest", "Q2", "Q3", "Q4 largest"]),
            # inside one test disaster the POST image is a single acquisition (constant angle and sun),
            # but the PRE images come from 2-3 different acquisitions, so those can be compared
            "off_nadir_pre": group_scores(df, "off_nadir_pre", unit=" deg") if df.off_nadir_pre.nunique() > 1 else [],
            "days_between": group_scores(df, "days_between", unit=" days") if df.days_between.round().nunique() > 1 else [],
            "off_nadir_post": group_scores(df, "off_nadir_post", unit=" deg") if df.off_nadir_post.nunique() > 1 else [],
            "per_disaster": {d: summarize(g.y.to_numpy(), g.pred.to_numpy())["macro_f1"] for d, g in df.groupby("disaster")},
            "metadata_spread": {c: sorted(df[c].round(1).unique().tolist()) for c in
                                ("off_nadir_post", "off_nadir_pre", "days_between", "sun_elev_post")},
        }

    factors = [("edge", "crop at tile edge"), ("area", "building size"), ("off_nadir_pre", "pre image off-nadir"),
               ("days_between", "pre to post gap"), ("off_nadir_post", "post image off-nadir")]
    factors = [f for f in factors if any(res[n][f[0]] for n in res)]
    fig, axes = plt.subplots(1, len(factors), figsize=(3.6 * len(factors), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (key, title) in zip(axes, factors):
        for i, n in enumerate(res):
            rows = res[n][key]
            if not rows:
                continue
            x = np.arange(len(rows)) + (i - (len(res) - 1) / 2) * 0.25
            acc = [r["accuracy"] for r in rows]
            err = np.array([[r["accuracy"] - r["acc_ci95"][0], r["acc_ci95"][1] - r["accuracy"]] for r in rows]).T
            ax.errorbar(x, acc, yerr=np.nan_to_num(err), fmt="o", capsize=3, label=n)
            ax.set_xticks(np.arange(len(rows)), [r["group"] for r in rows], rotation=30, ha="right", fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (95% tile bootstrap)")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Where the models break, held-out {args.name} (seed ensembles)")
    fig.tight_layout()
    Path(args.fig_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(args.fig_dir) / f"failures_{args.name}.png", dpi=150)
    plt.close(fig)

    md = []
    for n, r in res.items():
        md += [f"### {n} ({r['n_seeds']} seeds)", "", "| factor | group | n (tiles) | accuracy [95% CI] | macro-F1 | damaged share | missed damage | false alarms |",
               "|---|---|---|---|---|---|---|---|"]
        for key, title in factors:
            for row in r[key]:
                md.append(f"| {title} | {row['group']} | {row['n']} ({row['n_tiles']}) | {row['accuracy']:.3f} "
                          f"[{row['acc_ci95'][0]:.3f}, {row['acc_ci95'][1]:.3f}] | {row['macro_f1']:.3f} | "
                          f"{row['damaged_share']:.2f} | {row['missed_damage']:.2f} | {row['false_alarm']:.2f} |")
        md.append("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md), encoding="utf-8")
    save_json(res, out.with_suffix(".json"))
    print("\n".join(md))


if __name__ == "__main__":
    main()
