"""Does telling the model WHICH building to judge help, and where? (footprint mask experiment)

Compares groups of runs (seeds of one setting each) on exactly the same test buildings, split by
  - building size   : quartiles of the footprint area (edges from the test buildings), and
  - crowding        : how many OTHER buildings overlap the building's crop (crops.py --mask),
and both at once. The idea to check: the mask should help most where the crop holds several houses,
which is mostly small buildings in dense areas.

For every bin it reports macro-F1 / F1 minor / F1 major / accuracy per group (mean ± sd over seeds and
the seed ensemble), and for each group against the FIRST (reference) group:
  - delta macro-F1 of the seed ensembles with a 95% paired bootstrap CI (tiles resampled, both models
    scored on the same resample), and
  - in how many seeds the group beats the reference (seed i vs seed i).

Only needs test_predictions.npz of the runs and the --mask shards (for the crowding numbers); no GPU.
The reference runs can be the old 64 px runs: buildings are matched on (tile_id, uid).

Usage:
    python -m xbd_damage.footprint_analysis --shards data/crops128 --name michael `
        --group base64=runs/siamese_michael_s? crop128=runs/siamese_c128_michael_s? `
                mask128=runs/siamese_mask128_michael_s? `
        --out reports/results/footprint_michael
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

from .labels import DAMAGE_CLASSES
from .utils import save_json

K = len(DAMAGE_CLASSES)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------------------------------ inputs
def load_meta(shard_dir: str) -> pd.DataFrame:
    """Per-building size and crowding from the --mask shards (images are not loaded)."""
    files = sorted(Path(shard_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"no shards in {shard_dir}")
    parts = []
    for f in files:
        with np.load(f) as z:
            if "n_other" not in z.files:
                raise SystemExit(f"{f} has no crowding info: rebuild it with `xbd_damage.crops ... --mask`")
            parts.append(pd.DataFrame({"tile_id": z["tile_id"], "uid": z["uid"], "area": z["area"],
                                       "n_other": z["n_other"].astype(int), "other_frac": z["other_frac"],
                                       "disaster": f.stem}))
    return pd.concat(parts, ignore_index=True)


def load_group(pattern: str) -> list[pd.DataFrame]:
    """One frame per seed run: tile_id, uid, y, probs (n, 4)."""
    runs = sorted(r for r in glob.glob(pattern) if (Path(r) / "test_predictions.npz").exists())
    if not runs:
        raise SystemExit(f"no finished runs match {pattern}")
    out = []
    for r in runs:
        with np.load(Path(r) / "test_predictions.npz") as z:
            df = pd.DataFrame({"tile_id": z["tile_id"].astype(str), "uid": z["uid"].astype(str), "y": z["y"]})
            df["probs"] = list(z["probs"])
            df.attrs["run"] = r
            out.append(df)
    return out


def align(groups: dict[str, list[pd.DataFrame]], meta: pd.DataFrame):
    """Keep the buildings every run and the shards have; return meta frame, y, and probs per group/seed."""
    key = lambda df: df.tile_id + "|" + df.uid
    common = set(key(meta))
    for runs in groups.values():
        for df in runs:
            common &= set(key(df))
    if not common:
        raise SystemExit("the groups have no test buildings in common (different test disasters?)")
    m = meta[key(meta).isin(common)].drop_duplicates(["tile_id", "uid"]).copy()
    m["_k"] = key(m)
    m = m.sort_values("_k").reset_index(drop=True)
    probs, y = {}, None
    for name, runs in groups.items():
        probs[name] = []
        for df in runs:
            d = df[key(df).isin(common)].assign(_k=key).set_index("_k").loc[m["_k"]]
            yy = d["y"].to_numpy()
            if y is None:
                y = yy
            elif not np.array_equal(y, yy):
                raise SystemExit(f"labels differ for the same buildings in {df.attrs['run']}")
            probs[name].append(np.stack(d["probs"].to_numpy()))
    dropped = {name: [len(df) - len(m) for df in runs] for name, runs in groups.items()}
    return m, y, probs, dropped


# ------------------------------------------------------------------------------------------- bins
def size_bins(area: np.ndarray):
    edges = np.quantile(area, [0, 0.25, 0.5, 0.75, 1.0])
    b = np.clip(np.searchsorted(edges, area, side="right") - 1, 0, 3)
    labels = [f"Q{i + 1} ({edges[i]:.0f}-{edges[i + 1]:.0f} px²)" for i in range(4)]
    return b, labels, edges


def crowd_bins(n_other: np.ndarray, starts: list[int]):
    """starts = lower bounds, e.g. [0, 1, 3, 6] -> '0', '1-2', '3-5', '6+'."""
    b = np.searchsorted(np.asarray(starts), n_other, side="right") - 1
    labels = []
    for i, s in enumerate(starts):
        if i + 1 < len(starts):
            e = starts[i + 1] - 1
            labels.append(f"{s}" if e == s else f"{s}-{e}")
        else:
            labels.append(f"{s}+")
    return b, [f"{lab} other" for lab in labels]


# ---------------------------------------------------------------------------------------- metrics
def cm_of(y, pred) -> np.ndarray:
    return np.bincount(y * K + pred, minlength=K * K).reshape(K, K)


def scores_from_cm(cm: np.ndarray) -> dict:
    """Same definitions as metrics.summarize (averages over the classes present in y)."""
    tp = np.diag(cm).astype(float)
    sup, npred = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, npred, out=np.zeros(K), where=npred > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    present = sup > 0
    n = cm.sum()
    return {"n": int(n), "macro_f1": float(f1[present].mean()) if present.any() else float("nan"),
            "accuracy": float(tp.sum() / n) if n else float("nan"),
            "f1": f1.tolist(), "support": sup.tolist()}


def macro_f1_batch(cms: np.ndarray) -> np.ndarray:
    """Macro-F1 for a stack of confusion matrices (..., K, K)."""
    tp = np.diagonal(cms, axis1=-2, axis2=-1).astype(float)
    sup, npred = cms.sum(-1), cms.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(npred > 0, tp / np.maximum(npred, 1), 0.0)
        rec = np.where(sup > 0, tp / np.maximum(sup, 1), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = sup > 0
    return np.where(present.any(-1), (f1 * present).sum(-1) / np.maximum(present.sum(-1), 1), np.nan)


def tile_cms(tiles: np.ndarray, y: np.ndarray, pred: np.ndarray, bins: np.ndarray, n_bins: int):
    """Confusion matrix per (tile, bin): array (n_tiles, n_bins, K, K), for fast cluster bootstrap."""
    t_codes, t_idx = np.unique(tiles, return_inverse=True)
    flat = ((t_idx * n_bins + bins) * K + y) * K + pred
    return np.bincount(flat, minlength=len(t_codes) * n_bins * K * K).reshape(len(t_codes), n_bins, K, K)


def bootstrap_delta(tiles, y, pred_ref, pred_new, bins, n_bins, n_boot: int, seed: int = 0):
    """95% CI of macro-F1(new) - macro-F1(ref) per bin, resampling whole tiles (paired)."""
    a = tile_cms(tiles, y, pred_ref, bins, n_bins)
    b = tile_cms(tiles, y, pred_new, bins, n_bins)
    rng = np.random.default_rng(seed)
    n_t = a.shape[0]
    w = rng.multinomial(n_t, np.full(n_t, 1.0 / n_t), size=n_boot).astype(float)  # (n_boot, n_tiles)
    ca = np.einsum("bt,tnij->bnij", w, a)
    cb = np.einsum("bt,tnij->bnij", w, b)
    d = macro_f1_batch(cb) - macro_f1_batch(ca)  # (n_boot, n_bins)
    return np.nanpercentile(d, 2.5, axis=0), np.nanpercentile(d, 97.5, axis=0)


def analyse(name: str, m: pd.DataFrame, y: np.ndarray, probs: dict, crowd_starts: list[int],
            n_boot: int, min_n: int = 100) -> dict:
    names = list(probs)
    ref = names[0]
    sb, slab, sedges = size_bins(m["area"].to_numpy())
    cb, clab = crowd_bins(m["n_other"].to_numpy(), crowd_starts)
    # size x crowding, collapsed to 2 x 2 so every cell has enough buildings:
    # small = size Q1-Q2, crowded = at least as many neighbours as the median building
    med = int(np.median(m["n_other"]))
    crowded = m["n_other"].to_numpy() >= max(med, 1)
    small = sb <= 1
    gb = small.astype(int) * 2 + crowded.astype(int)  # 0 large/sparse 1 large/crowded 2 small/sparse 3 small/crowded
    t = max(med, 1)
    sparse = "0 other" if t == 1 else f"0-{t - 1} other"
    glab = [f"large (Q3-Q4), {sparse}", f"large (Q3-Q4), {t}+ other",
            f"small (Q1-Q2), {sparse}", f"small (Q1-Q2), {t}+ other"]
    splits = {"all": (np.zeros(len(y), int), ["all test buildings"]),
              "size": (sb, slab), "crowding": (cb, clab), "size_x_crowding": (gb, glab)}

    tiles = m["tile_id"].to_numpy()
    ens = {g: np.mean(p, axis=0).argmax(1) for g, p in probs.items()}
    seeds = {g: [p.argmax(1) for p in ps] for g, ps in probs.items()}
    out = {"name": name, "reference": ref, "groups": {g: len(ps) for g, ps in probs.items()},
           "n_buildings": int(len(y)), "n_tiles": int(len(np.unique(tiles))),
           "size_edges_px2": sedges.tolist(), "crowding_starts": crowd_starts,
           "median_n_other": med, "share_with_other_building": float((m["n_other"] > 0).mean()),
           "spearman_size_vs_crowding": float(pd.Series(m["area"]).rank().corr(pd.Series(m["n_other"]).rank())),
           "splits": {}}
    for split, (bins, labels) in splits.items():
        nb = len(labels)
        cis = {g: bootstrap_delta(tiles, y, ens[ref], ens[g], bins, nb, n_boot) for g in names[1:]}
        rows = []
        for b, lab in enumerate(labels):
            sel = bins == b
            row = {"bin": lab, "n": int(sel.sum()), "n_tiles": int(len(np.unique(tiles[sel]))),
                   "class_counts": np.bincount(y[sel], minlength=K).tolist(), "few": bool(sel.sum() < min_n),
                   "groups": {}}
            for g in names:
                per_seed = [scores_from_cm(cm_of(y[sel], p[sel])) for p in seeds[g]]
                e = scores_from_cm(cm_of(y[sel], ens[g][sel]))
                mf = np.array([s["macro_f1"] for s in per_seed])
                row["groups"][g] = {
                    "macro_f1_seeds": mf.tolist(),
                    "macro_f1_mean": float(np.nanmean(mf)), "macro_f1_sd": float(np.nanstd(mf, ddof=1)) if len(mf) > 1 else 0.0,
                    "macro_f1_ensemble": e["macro_f1"], "accuracy_ensemble": e["accuracy"],
                    "f1_minor_ensemble": e["f1"][1], "f1_major_ensemble": e["f1"][2],
                    "f1_ensemble": e["f1"],
                }
                if g != ref:
                    d = e["macro_f1"] - row["groups"][ref]["macro_f1_ensemble"]
                    k = min(len(seeds[g]), len(seeds[ref]))
                    wins = sum(row["groups"][g]["macro_f1_seeds"][i] > row["groups"][ref]["macro_f1_seeds"][i]
                               for i in range(k))
                    row["groups"][g].update(delta_ensemble=float(d),
                                            delta_ci95=[float(cis[g][0][b]), float(cis[g][1][b])],
                                            delta_seed_mean=float(np.nanmean(mf) - row["groups"][ref]["macro_f1_mean"]),
                                            seeds_better=f"{wins}/{k}")
            rows.append(row)
        out["splits"][split] = rows
    return out


# ----------------------------------------------------------------------------------------- output
def to_markdown(res: dict) -> str:
    names = list(res["groups"])
    ref = res["reference"]
    L = [f"# Footprint mask analysis: {res['name']}", "",
         f"{res['n_buildings']:,} test buildings on {res['n_tiles']} tiles, matched across all runs. "
         f"Groups (seeds): " + ", ".join(f"{g} ({n})" for g, n in res["groups"].items()) + f". Reference: **{ref}**.",
         "",
         f"{res['share_with_other_building']:.0%} of the crops contain at least one other building "
         f"(median {res['median_n_other']} others). Size and crowding are correlated "
         f"(Spearman {res['spearman_size_vs_crowding']:+.2f}): the crop is 1.5x the building with a 32 px "
         "minimum, so small buildings get a relatively larger window with more neighbours in it. "
         "The size x crowding table separates the two.",
         "",
         "Delta = ensemble macro-F1 minus the reference ensemble, 95% CI from a paired tile bootstrap; "
         "'seeds' = in how many seeds the group beats the reference seed with the same index. "
         "Bins with fewer than 100 buildings are marked with *.", ""]
    titles = {"all": "Overall", "size": "By building size (area quartile)",
              "crowding": "By crowding (other buildings in the crop)", "size_x_crowding": "Size x crowding"}
    for split, rows in res["splits"].items():
        L += [f"## {titles[split]}", ""]
        hdr = ["bin", "n"] + [f"{g} macro-F1" for g in names] + \
              [f"{g} delta [95% CI], seeds" for g in names if g != ref]
        L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for r in rows:
            cells = [r["bin"] + (" *" if r["few"] else ""), f"{r['n']:,}"]
            for g in names:
                s = r["groups"][g]
                cells.append(f"{s['macro_f1_mean']:.3f} ± {s['macro_f1_sd']:.3f} (ens {s['macro_f1_ensemble']:.3f})")
            for g in names:
                if g == ref:
                    continue
                s = r["groups"][g]
                lo, hi = s["delta_ci95"]
                cells.append(f"{s['delta_ensemble']:+.3f} [{lo:+.3f}, {hi:+.3f}], {s['seeds_better']}")
            L.append("| " + " | ".join(cells) + " |")
        L += ["", "F1 minor / F1 major (ensembles):", ""]
        hdr2 = ["bin", "class counts (no/minor/major/destroyed)"] + [f"{g}" for g in names]
        L += ["| " + " | ".join(hdr2) + " |", "|" + "---|" * len(hdr2)]
        for r in rows:
            cells = [r["bin"], "/".join(str(c) for c in r["class_counts"])]
            cells += [f"{r['groups'][g]['f1_minor_ensemble']:.3f} / {r['groups'][g]['f1_major_ensemble']:.3f}" for g in names]
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def plot(res: dict, path: Path) -> None:
    names = list(res["groups"])
    ref = res["reference"]
    others = [g for g in names if g != ref]
    panels = [("size", "Building size (area quartile)"), ("crowding", "Other buildings in the crop")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 2]})
    for col, (split, title) in enumerate(panels):
        rows = res["splits"][split]
        x = np.arange(len(rows))
        labels = [r["bin"].replace(" (", "\n(").replace(" other", "") + (" *" if r["few"] else "") for r in rows]
        ax = axes[0, col]
        w = 0.8 / len(names)
        for i, g in enumerate(names):
            mean = [r["groups"][g]["macro_f1_mean"] for r in rows]
            sd = [r["groups"][g]["macro_f1_sd"] for r in rows]
            ax.bar(x + (i - (len(names) - 1) / 2) * w, mean, w * 0.9, color=COLORS[i % len(COLORS)],
                   label=g, zorder=2)
            ax.errorbar(x + (i - (len(names) - 1) / 2) * w, mean, yerr=sd, fmt="none", ecolor=INK2,
                        elinewidth=1, capsize=2, zorder=3)
        ax.set_xticks(x, labels, fontsize=8, color=INK2)
        ax.set_ylabel("macro-F1 (mean ± sd over seeds)", color=INK2)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_ylim(0, max(0.6, ax.get_ylim()[1]))
        ax = axes[1, col]
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        w2 = 0.6 / max(len(others), 1)
        for i, g in enumerate(others):
            ci = np.array([r["groups"][g]["delta_ci95"] for r in rows])
            d = np.array([r["groups"][g]["delta_ensemble"] for r in rows])
            xx = x + (i - (len(others) - 1) / 2) * w2
            ax.errorbar(xx, d, yerr=[d - ci[:, 0], ci[:, 1] - d], fmt="o", ms=6,
                        color=COLORS[(names.index(g)) % len(COLORS)], elinewidth=2, capsize=3,
                        zorder=3)
        ax.set_xticks(x, labels, fontsize=8, color=INK2)
        ax.set_ylabel("Δ macro-F1 vs " + ref + "\n(ensemble, 95% CI)", color=INK2)
    for ax in axes.flat:
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2)
    fig.suptitle(f"Footprint mask: where does it help? ({res['name']}, {res['n_buildings']:,} test buildings)",
                 color=INK, fontsize=12, x=0.01, ha="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i % len(COLORS)]) for i in range(len(names))]
    fig.legend(handles, [g + (" (reference)" if g == ref else "") for g in names], frameon=False, fontsize=9,
               ncol=len(names), loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", default="data/crops128", help="shards built with crops.py --mask")
    ap.add_argument("--group", nargs="+", required=True,
                    help="name=glob of run dirs, one per setting; the FIRST is the reference")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>.md")
    ap.add_argument("--fig-dir", default="reports/figures")
    ap.add_argument("--crowd-bins", type=int, nargs="+", default=[0, 1, 3, 6],
                    help="lower bounds of the crowding bins (number of other buildings in the crop)")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    groups = {}
    for g in args.group:
        name, pat = g.split("=", 1)
        groups[name] = load_group(pat)
    m, y, probs, dropped = align(groups, load_meta(args.shards))
    res = analyse(args.name, m, y, probs, args.crowd_bins, args.n_boot)
    res["buildings_dropped_per_run"] = dropped
    out = Path(args.out)
    save_json(res, out.with_suffix(".json"))
    out.with_suffix(".md").write_text(to_markdown(res), encoding="utf-8")
    plot(res, Path(args.fig_dir) / f"footprint_{args.name}.png")
    print(to_markdown(res))
    print("saved", out.with_suffix(".json"), out.with_suffix(".md"), Path(args.fig_dir) / f"footprint_{args.name}.png")


if __name__ == "__main__":
    main()
