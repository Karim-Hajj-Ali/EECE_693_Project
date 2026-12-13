"""Does a mask run actually use the footprint mask? (TECHNICAL_NOTES Section 28)

Scores the test set of each mask run twice with its own best.pt (the epoch matthew chose): once as
trained, and once with the mask channel set to 0 for every building, on the pre and the post crop.
With the mask gone the network sees no footprint at all, which is what it saw at step 0 of training
(the mask filters start at zero). If the model relies on the mask, macro-F1 drops and a fair share of
the predictions change; if it learned to ignore the mask, almost nothing changes. Same idea as
`fusion check` for the context features.

The "normal" score is recomputed here and compared with the run's own results.json, as a check
that the run was loaded the right way.

Usage:
    python -m xbd_damage.mask_check --runs "runs/siamese_mval_mask96_*" --shards data/crops96 \
        --out reports/results/mask_check
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .datasets import make_datasets
from .metrics import summarize, three_class
from .models import build_model
from .utils import save_json


@torch.no_grad()
def predict(model, ds, device, zero_mask: bool, bs: int = 256) -> np.ndarray:
    """fp32 like the evaluation in train.py. The mask is channel 3 of both the pre and the post crop
    (early fusion stacks them into 8 channels inside the model, so this covers it too)."""
    model.eval()
    preds = []
    for pre, post, _ in DataLoader(ds, batch_size=bs, shuffle=False):
        if zero_mask:
            pre[:, 3] = 0.0
            post[:, 3] = 0.0
        preds.append(model(pre.to(device), post.to(device)).float().argmax(1).cpu().numpy())
    return np.concatenate(preds)


def check_run(run: Path, shards: str | None, device) -> dict:
    r = json.loads((run / "results.json").read_text())
    a = r["args"]
    if not a.get("mask"):
        raise ValueError(f"{run.name} was not trained with --mask")
    ds = make_datasets(shards or a["shards"], a["test_disasters"], a["val_frac"], a["seed"],
                       exclude_train=a.get("exclude_train"), val_disasters=a.get("val_disasters"),
                       use_mask=True, diag_tile_val=a.get("diag_tile_val", False))["test"]
    model = build_model(a["model"], False, upsample=a.get("upsample"), backbone=a.get("backbone", "resnet18"),
                        mask=True)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    model.to(device)
    out = {"run": run.name, "n_test": int(len(ds))}
    preds = {}
    for mode, zero in (("normal", False), ("no_mask", True)):
        p = predict(model, ds, device, zero)
        s = summarize(ds.y, p)
        preds[mode] = p
        out[mode] = {"macro_f1": s["macro_f1"], "damage_f1": s["damage_f1"], "accuracy": s["accuracy"],
                     "macro_f1_3class": three_class(s["confusion_matrix"])["macro_f1"],
                     "f1": {c: v["f1"] for c, v in s["per_class"].items()}}
    out["no_mask"]["changed_predictions"] = float((preds["no_mask"] != preds["normal"]).mean())
    out["drop_macro_f1"] = out["normal"]["macro_f1"] - out["no_mask"]["macro_f1"]
    out["normal_matches_results_json"] = abs(out["normal"]["macro_f1"] - r["test"]["macro_f1"]) < 1e-4
    return out


def to_markdown(rows: list[dict]) -> str:
    L = ["# Does the model use the footprint mask? (mask zeroed at test time)", "",
         "best.pt of each run (epoch chosen on matthew), test set scored as trained and with the mask channel "
         "set to 0 on the pre and post crop.", "",
         "| run | macro-F1 | macro-F1, no mask | drop | 3 classes | 3 classes, no mask | predictions changed |",
         "|---|---|---|---|---|---|---|"]
    for r in rows:
        n, z = r["normal"], r["no_mask"]
        L.append(f"| {r['run']} | {n['macro_f1']:.3f} | {z['macro_f1']:.3f} | {r['drop_macro_f1']:+.3f} | "
                 f"{n['macro_f1_3class']:.3f} | {z['macro_f1_3class']:.3f} | {z['changed_predictions']:.1%} |")
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["run"].rsplit("_s", 1)[0], []).append(r)
    if any(len(g) > 1 for g in groups.values()):
        L += ["", "| group | seeds | mean drop in macro-F1 (sd) | mean share of predictions changed |", "|---|---|---|---|"]
        for k, g in groups.items():
            d = np.array([r["drop_macro_f1"] for r in g])
            c = np.mean([r["no_mask"]["changed_predictions"] for r in g])
            sd = f"{d.std(ddof=1):.3f}" if len(d) > 1 else "-"
            L.append(f"| {k} | {len(g)} | {d.mean():+.3f} ({sd}) | {c:.1%} |")
    bad = [r["run"] for r in rows if not r["normal_matches_results_json"]]
    if bad:
        L += ["", f"Warning: the recomputed normal score differs from results.json for {', '.join(bad)}."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders or glob patterns")
    ap.add_argument("--shards", default=None, help="mask shard folder (default: the one in each run's args)")
    ap.add_argument("--out", default=None, help="output prefix for a summary .md / .json over all runs")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = sorted({Path(p) for pat in args.runs for p in glob.glob(pat) if (Path(p) / "best.pt").exists()})
    rows = []
    for run in runs:
        if not json.loads((run / "results.json").read_text())["args"].get("mask"):
            print("skip (no mask)", run.name)
            continue
        res = check_run(run, args.shards, device)
        save_json(res, run / "mask_check.json")
        rows.append(res)
        print(run.name, f"normal {res['normal']['macro_f1']:.4f}  no mask {res['no_mask']['macro_f1']:.4f}  "
                        f"changed {res['no_mask']['changed_predictions']:.1%}")
    if args.out and rows:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_json({"runs": rows}, out.with_suffix(".json"))
        out.with_suffix(".md").write_text(to_markdown(rows), encoding="utf-8")
        print(to_markdown(rows))


if __name__ == "__main__":
    main()
