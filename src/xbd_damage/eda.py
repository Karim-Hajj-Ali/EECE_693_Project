"""Exploratory data analysis: class balance, per-disaster stats, building sizes, sample pairs.

Usage:
    python -m xbd_damage.eda --index data/index.csv --shards data/crops --out reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .labels import DAMAGE_CLASSES
from .utils import load_shards, save_json

COLORS = ["#4daf4a", "#ffd92f", "#ff7f00", "#e41a1c"]  # green -> red damage scale


def class_distribution(df: pd.DataFrame, fig_dir: Path) -> pd.DataFrame:
    tab = (df.groupby(["disaster", "label"]).size().unstack(fill_value=0)
           .reindex(columns=DAMAGE_CLASSES, fill_value=0))
    tab["total"] = tab.sum(axis=1)
    tab = tab.sort_values("total", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1, 2]})
    overall = df.label.value_counts().reindex(DAMAGE_CLASSES, fill_value=0)
    axes[0].bar(range(4), overall.values, color=COLORS)
    axes[0].set_xticks(range(4), DAMAGE_CLASSES, rotation=20)
    axes[0].set_yscale("log")
    axes[0].set_title("Buildings per damage class (log scale)")
    for i, v in enumerate(overall.values):
        axes[0].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=8)

    frac = tab[DAMAGE_CLASSES].div(tab["total"], axis=0)
    bottom = np.zeros(len(frac))
    for c, col in zip(DAMAGE_CLASSES, COLORS):
        axes[1].bar(range(len(frac)), frac[c].values, bottom=bottom, color=col, label=c)
        bottom += frac[c].values
    axes[1].set_xticks(range(len(frac)), frac.index, rotation=70, ha="right", fontsize=8)
    axes[1].set_ylabel("fraction of buildings")
    axes[1].set_title("Class mix per disaster (differs a lot => distribution shift)")
    axes[1].legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.45))
    fig.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close(fig)
    return tab


def size_analysis(df: pd.DataFrame, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    data = [np.log10(df.loc[df.label == c, "area"].clip(lower=1)) for c in DAMAGE_CLASSES]
    ax.boxplot(data, tick_labels=DAMAGE_CLASSES, showfliers=False)
    ax.set_ylabel("log10 footprint area (px$^2$)")
    ax.set_title("Building size by damage class")
    fig.tight_layout()
    fig.savefig(fig_dir / "area_by_class.png", dpi=150)
    plt.close(fig)


def sample_pairs(shard_dir: str, fig_dir: Path, n_per_class: int = 5, seed: int = 0) -> None:
    data = load_shards(shard_dir)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(4 * 2, n_per_class, figsize=(2.0 * n_per_class, 2.0 * 8))
    for ci, cname in enumerate(DAMAGE_CLASSES):
        idx = np.flatnonzero(data["y"] == ci)
        pick = rng.choice(idx, size=min(n_per_class, len(idx)), replace=False) if len(idx) else []
        for j in range(n_per_class):
            for row, label in ((2 * ci, "pre"), (2 * ci + 1, "post")):
                ax = axes[row, j]
                ax.axis("off")
                if j < len(pick):
                    ax.imshow(data["X"][pick[j], row % 2])
                    if j == 0:
                        ax.set_title(f"{cname} - {label}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "sample_pairs.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", default="data/index.csv")
    ap.add_argument("--shards", default=None, help="crop shard dir (optional, for sample image grid)")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.index)

    tab = class_distribution(df, fig_dir)
    size_analysis(df, fig_dir)
    if args.shards:
        sample_pairs(args.shards, fig_dir)

    per_disaster = (df.groupby("disaster")
                    .agg(disaster_type=("disaster_type", "first"), sensor=("sensor", "first"),
                         gsd_mean=("gsd", "mean"), tiles=("tile_id", "nunique"),
                         buildings=("uid", "size"), median_area=("area", "median"))
                    .join(tab[DAMAGE_CLASSES]))
    per_disaster.to_csv(out / "per_disaster_stats.csv")
    summary = {
        "buildings": int(len(df)),
        "tiles": int(df.tile_id.nunique()),
        "disasters": int(df.disaster.nunique()),
        "class_counts": {c: int((df.label == c).sum()) for c in DAMAGE_CLASSES},
        "class_fraction": {c: float((df.label == c).mean()) for c in DAMAGE_CLASSES},
        "median_area_px2": float(df.area.median()),
    }
    save_json(summary, out / "eda_summary.json")
    print(per_disaster.to_string())
    print(summary)


if __name__ == "__main__":
    main()
