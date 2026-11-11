"""Population context for every building from the GHSL population grid (modality 1 of the multimodal plan).

Source: GHS-POP R2015A, epoch 2015, 250 m, Mollweide (ESRI:54009), from the European Commission JRC
(file GHS_POP_GPW42015_GLOBE_R2015A_54009_250_v1_0). We use this old release on purpose: it was
published in 2016, so it existed before 9 of our 10 disasters (hurricane-matthew, Oct 2016, is the
unclear one and is only ever a training disaster). Newer GHSL releases were made after the events
and would break the time rule from docs/MULTIMODAL_PLAN.md.

Two steps:

    # 1) features for every building in the index -> data/context_ghsl.csv
    python -m xbd_damage.ghsl features --index data/index.csv \
        --raster data/ghsl/GHS_POP_GPW42015_GLOBE_R2015A_54009_250_v1_0.tif --out data/context_ghsl.csv

    # 2) EDA figures + "can population alone predict damage?" check (run C of the plan, CPU only)
    python -m xbd_damage.ghsl report --context data/context_ghsl.csv --shards data/crops \
        --out reports/results/ghsl_context --fig-dir reports/figures

Features (per building, from the cell its centre falls in):
    pop_cell, pop_3x3, pop_5x5   people in the cell / the 3x3 (750 m) / the 5x5 (1.25 km) window
    log_*                        log(1 + value), what the model actually sees
    rank_*                       percentile of log_* inside the building's own disaster (0..1). This
                                 version can not tell disasters apart by how dense they are overall,
                                 which is the shortcut we worry about.
    ghsl_missing                 1 if the cell is outside the grid or has no data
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
from .metrics import summarize
from .splits import split_mask
from .utils import save_json

LEVELS = ("cell", "3x3", "5x5")
FEATS_LOG = [f"log_pop_{k}" for k in LEVELS]
FEATS_RANK = [f"rank_pop_{k}" for k in LEVELS]


def window_sums(arr: np.ndarray, size: int) -> np.ndarray:
    """Sum over a size x size window centred on every cell (zero outside), via an integral image."""
    r = size // 2
    a = np.pad(arr, r + 1)
    c = a.cumsum(0).cumsum(1)
    h, w = arr.shape
    i0, j0 = np.arange(h)[:, None] + 1, np.arange(w)[None, :] + 1  # top-left corner in padded coords
    i1, j1 = i0 + size - 1, j0 + size - 1
    return c[i1, j1] - c[i0 - 1, j1] - c[i1, j0 - 1] + c[i0 - 1, j0 - 1]


def sample_population(lon: np.ndarray, lat: np.ndarray, raster: str, pad: int = 3) -> pd.DataFrame:
    """Read only the part of the grid around the given points and return the three window sums."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    out = pd.DataFrame({f"pop_{k}": np.full(len(lon), np.nan) for k in LEVELS})
    with rasterio.open(raster) as src:
        tf = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        x, y = tf.transform(lon, lat)
        rows, cols = rasterio.transform.rowcol(src.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        ok = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        if not ok.any():
            return out
        r0, r1 = max(rows[ok].min() - pad, 0), min(rows[ok].max() + pad + 1, src.height)
        c0, c1 = max(cols[ok].min() - pad, 0), min(cols[ok].max() + pad + 1, src.width)
        arr = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float64)
        nodata = src.nodata
    bad = ~np.isfinite(arr) | (arr < 0)
    if nodata is not None:
        bad |= arr == nodata
    arr[bad] = 0.0
    sums = {"cell": arr, "3x3": window_sums(arr, 3), "5x5": window_sums(arr, 5)}
    rr, cc = rows[ok] - r0, cols[ok] - c0
    for k, s in sums.items():
        out.loc[ok, f"pop_{k}"] = s[rr, cc]
    cell_bad = np.ones(len(lon), dtype=bool)
    cell_bad[ok] = bad[rr, cc]
    out["ghsl_missing"] = cell_bad.astype(int)
    return out


def build_context(index: pd.DataFrame, raster: str) -> pd.DataFrame:
    parts = []
    for d, g in index.groupby("disaster", sort=True):  # one small window per disaster
        feats = sample_population(g["lon"].to_numpy(), g["lat"].to_numpy(), raster)
        feats.index = g.index
        parts.append(feats)
    ctx = pd.concat(parts).loc[index.index]
    df = index[["tile_id", "uid", "disaster", "disaster_type", "label_id", "lon", "lat"]].join(ctx)
    for k in LEVELS:
        df[f"log_pop_{k}"] = np.log1p(df[f"pop_{k}"].fillna(0))
        df[f"rank_pop_{k}"] = df.groupby("disaster")[f"log_pop_{k}"].rank(pct=True)
    df["ghsl_missing"] = df["ghsl_missing"].fillna(1).astype(int)
    return df


# ----------------------------------------------------------------------------------------- report
def crop_keys(shards: str) -> pd.DataFrame:
    """(disaster, tile_id, uid) of the buildings in the crop shards, without loading the images."""
    rows = []
    for f in sorted(Path(shards).glob("*.npz")):
        with np.load(f) as z:
            rows.append(pd.DataFrame({"disaster": f.stem, "tile_id": z["tile_id"], "uid": z["uid"]}))
    return pd.concat(rows, ignore_index=True)


def population_only_baseline(df: pd.DataFrame, test: list[str], feats: list[str]) -> dict:
    """Run C of the plan: a gradient-boosted classifier that only sees population features."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    d, t = df["disaster"].to_numpy(), df["tile_id"].to_numpy()
    tr = split_mask(d, t, "train", test)
    te = split_mask(d, t, "test", test)
    X, y = df[feats + ["ghsl_missing"]].to_numpy(), df["label_id"].to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=0)
    clf.fit(X[tr], y[tr])
    s = summarize(y[te], clf.predict(X[te]))
    return {"macro_f1": s["macro_f1"], "damage_f1": s["damage_f1"], "accuracy": s["accuracy"],
            "f1": {c: s["per_class"][c]["f1"] for c in DAMAGE_CLASSES}}


def cmd_report(args) -> None:
    ctx = pd.read_csv(args.context)
    keys = crop_keys(args.shards)
    df = keys.merge(ctx, on=["tile_id", "uid", "disaster"], how="left", validate="one_to_one")
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    res = {"n_buildings": int(len(df)), "missing_share": float(df["ghsl_missing"].mean()),
           "missing_by_disaster": df.groupby("disaster")["ghsl_missing"].mean().round(4).to_dict()}

    # per-disaster density and how it relates to damage
    per = df.groupby("disaster").agg(median_pop_3x3=("pop_3x3", "median"), mean_log_3x3=("log_pop_3x3", "mean"),
                                     missing=("ghsl_missing", "mean"))
    by_class = df.pivot_table(index="disaster", columns="label_id", values="log_pop_3x3", aggfunc="mean")
    by_class.columns = [DAMAGE_CLASSES[c] for c in by_class.columns]
    res["per_disaster"] = per.round(3).to_dict(orient="index")
    res["mean_log_pop_3x3_by_class"] = by_class.round(3).to_dict(orient="index")
    # within-disaster rank correlation between density and damage level
    res["spearman_within_disaster"] = {
        d: float(g["log_pop_3x3"].rank().corr(g["label_id"].rank())) for d, g in df.groupby("disaster")}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.1, 1]})
    names = sorted(df["disaster"].unique())
    axes[0].boxplot([df.loc[df.disaster == d, "log_pop_3x3"] for d in names], showfliers=False)
    axes[0].set_xticks(range(1, len(names) + 1), names, rotation=40, ha="right", fontsize=8)
    axes[0].set_ylabel("log(1 + people within ~750 m)")
    axes[0].set_title("Population around the buildings differs a lot between disasters", fontsize=10)
    w = 0.2
    for k in range(4):
        vals = [by_class.loc[d, DAMAGE_CLASSES[k]] if DAMAGE_CLASSES[k] in by_class and not np.isnan(by_class.loc[d, DAMAGE_CLASSES[k]]) else np.nan
                for d in names]
        axes[1].bar(np.arange(len(names)) + (k - 1.5) * w, vals, w, label=DAMAGE_CLASSES[k])
    axes[1].set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
    axes[1].set_ylabel("mean log population (3x3)")
    axes[1].set_title("...and within a disaster, by damage class", fontsize=10)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "ghsl_population_eda.png", dpi=150)
    plt.close(fig)

    # map of one disaster: is damage spatially clustered with density?
    for d in ("hurricane-michael", "santa-rosa-wildfire"):
        g = df[df.disaster == d]
        if g.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        s0 = axes[0].scatter(g.lon, g.lat, c=g.log_pop_3x3, s=2, cmap="viridis")
        fig.colorbar(s0, ax=axes[0], label="log population (3x3)")
        axes[0].set_title(f"{d}: population context (GHSL 2015)", fontsize=10)
        cols = np.array(["#bbbbbb", "#f2c14e", "#f78154", "#b4161b"])
        axes[1].scatter(g.lon, g.lat, c=cols[g.label_id.to_numpy()], s=2)
        for k in range(4):
            axes[1].scatter([], [], c=cols[k], s=12, label=DAMAGE_CLASSES[k])
        axes[1].legend(fontsize=7, markerscale=1.5)
        axes[1].set_title(f"{d}: damage labels", fontsize=10)
        for ax in axes:
            ax.set_xlabel("lon")
            ax.set_ylabel("lat")
            ax.tick_params(labelsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"ghsl_map_{d}.png", dpi=150)
        plt.close(fig)

    # run C: how much damage is predictable from population alone?
    settings = {"michael": ["hurricane-michael"], "fires": ["santa-rosa-wildfire", "socal-fire"]}
    res["population_only"] = {}
    for name, test in settings.items():
        res["population_only"][name] = {"raw_log": population_only_baseline(df, test, FEATS_LOG),
                                        "rank_within_disaster": population_only_baseline(df, test, FEATS_RANK)}
    md = ["| held-out | features | macro-F1 | accuracy | F1 no / minor / major / destroyed |", "|---|---|---|---|---|"]
    for name, r in res["population_only"].items():
        for k, v in r.items():
            md.append(f"| {name} | {k} | {v['macro_f1']:.3f} | {v['accuracy']:.3f} | "
                      + " / ".join(f"{v['f1'][c]:.3f}" for c in DAMAGE_CLASSES) + " |")
    md += ["", "| disaster | median people in 3x3 (750 m) | mean log pop 3x3 | missing | Spearman(density, damage) |",
           "|---|---|---|---|---|"]
    for d in names:
        p = res["per_disaster"][d]
        md.append(f"| {d} | {p['median_pop_3x3']:.0f} | {p['mean_log_3x3']:.2f} | {p['missing']:.3f} | "
                  f"{res['spearman_within_disaster'][d]:+.3f} |")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    save_json(res, out.with_suffix(".json"))
    print("\n".join(md))


def cmd_features(args) -> None:
    index = pd.read_csv(args.index)
    if "lon" not in index:
        raise SystemExit("index has no lon/lat, rebuild it with the current xbd_damage.index")
    df = build_context(index, args.raster)
    df.to_csv(args.out, index=False)
    print(f"{len(df):,} buildings -> {args.out}; missing share {df.ghsl_missing.mean():.4f}")
    print(df.groupby("disaster")[["pop_cell", "pop_3x3", "pop_5x5"]].median().round(1).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--index", default="data/index.csv")
    f.add_argument("--raster", required=True)
    f.add_argument("--out", default="data/context_ghsl.csv")
    r = sub.add_parser("report")
    r.add_argument("--context", default="data/context_ghsl.csv")
    r.add_argument("--shards", default="data/crops")
    r.add_argument("--out", required=True)
    r.add_argument("--fig-dir", default="reports/figures")
    args = ap.parse_args()
    cmd_features(args) if args.cmd == "features" else cmd_report(args)


if __name__ == "__main__":
    main()
