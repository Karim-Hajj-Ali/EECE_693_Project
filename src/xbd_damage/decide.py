"""Phase 2 decision (TECHNICAL_NOTES Section 31.2), from hurricane-matthew numbers ONLY.

Reads results.json["val"]["macro_f1"] (the SWA model scored on the validation disaster) of each run
and nothing else: test fields are never opened here.

    python -m xbd_damage.decide --runs ..\\xbd_work\\runs --out reports\\results\\phase2_decision

A candidate is kept for a setting if mean(cand) - mean(ref) > max(sd_cand, sd_ref) and at least 2 of
its 3 seeds are above mean(ref). Candidates with fewer than 3 finished seeds are not kept.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

SETTINGS = ("michael", "fires")
# candidate -> reference it is compared against
CANDIDATES = {"c2inv": "base", "c1hz": "base", "c1hznp": "base", "mask96": "c96", "r50": "base",
              # second group (TECHNICAL_NOTES 31.8): run from a later commit, compared with the base rerun there
              "c5focal": "b:base", "c6ord": "b:base", "c7photo": "b:base", "c8clahe": "b:base"}


def _split(v: str) -> tuple[str, str]:
    """'b:base' -> ('p1b', 'base'); 'c5focal' -> ('p1b', 'c5focal'); 'c2inv' -> ('p1', 'c2inv')."""
    if v.startswith("b:"):
        return "p1b", v[2:]
    return ("p1b", v) if v in ("c5focal", "c6ord", "c7photo", "c8clahe") else ("p1", v)
SEEDS = (0, 1, 2)


def matthew_scores(runs: Path, prefix: str, variant: str, setting: str) -> dict[int, float]:
    out = {}
    for s in SEEDS:
        f = runs / f"{prefix}_{variant}_{setting}_s{s}" / "results.json"
        if f.exists():
            r = json.loads(f.read_text())
            assert r["args"].get("val_disasters") == ["hurricane-matthew"], f  # leakage guard
            assert "hurricane-matthew" not in r["split_info"]["train"]["disasters"], f
            out[s] = float(r["val"]["macro_f1"])
    return out


def stats(v: dict[int, float]) -> dict:
    a = np.array(list(v.values()), float)
    return {"seeds": {str(k): x for k, x in v.items()}, "n": len(a),
            "mean": float(a.mean()) if len(a) else None,
            "sd": float(a.std(ddof=1)) if len(a) > 1 else None}


def keep_rule(c: dict, r: dict) -> tuple[bool, str]:
    if c["n"] < 3 or r["n"] < 3:
        return False, f"not kept: only {c['n']} / {r['n']} seeds finished (rule 31.2.5)"
    margin = max(c["sd"], r["sd"])
    diff = c["mean"] - r["mean"]
    above = sum(x > r["mean"] for x in c["seeds"].values())
    ok = diff > margin and above >= 2
    return ok, (f"{'KEPT' if ok else 'not kept'}: diff {diff:+.4f} vs margin {margin:.4f}; "
                f"{above}/3 seeds above the reference mean")


def decide(runs: Path, prefix: str = "p1", combo_prefix: str = "p2") -> dict:
    out = {"written": dt.datetime.now().astimezone().isoformat(timespec="minutes"), "source": "matthew val macro-F1 only",
           "settings": {}}
    for k in SETTINGS:
        names = ["base", "c96", "b:base"] + list(CANDIDATES)
        sc = {v: stats(matthew_scores(runs, *_split(v), k)) for v in names}
        rows, kept = {}, []
        for cand, ref in CANDIDATES.items():
            if cand == "c1hznp" and k != "fires":
                continue
            if sc[cand]["n"] == 0:
                rows[cand] = {"reference": ref, "verdict": "not run"}
                continue
            ok, why = keep_rule(sc[cand], sc[ref])
            rows[cand] = {"reference": ref, "kept": ok, "verdict": why}
            if ok:
                kept.append(cand)
        # fires: perimeter rule
        notes = []
        if "c1hz" in kept and "c1hznp" in kept:
            kept.remove("c1hz")
            notes.append("C1 and C1-noperim both kept: use C1-noperim (no near-label feature)")
        elif "c1hznp" in kept and "c1hz" not in kept:
            notes.append("C1-noperim kept, C1 with perimeters not kept: use C1-noperim")
        elif "c1hz" in kept:
            notes.append("FLAG: only C1 WITH fire perimeters is kept; used, but flagged in every table" if k == "fires"
                         else "C1 kept")
        best_single = max(kept, key=lambda c: sc[c]["mean"]) if kept else None
        entry = {"scores": sc, "candidates": rows, "kept": kept, "notes": notes, "best_single": best_single}
        if len(kept) >= 2:
            combo = stats(matthew_scores(runs, combo_prefix, "combo", k))
            entry["combination"] = {"members": kept, "scores": combo}
            if combo["n"] == 0:
                entry["choice"] = None
                entry["status"] = "combination must be trained (3 seeds) before the choice"
            else:
                ok, why = keep_rule(combo, sc[best_single])
                entry["combination"]["verdict"] = why + f" (vs best single {best_single})"
                entry["choice"] = "combo:" + "+".join(kept) if ok else best_single
        else:
            entry["choice"] = best_single or "base"
        out["settings"][k] = entry
    return out


def to_md(d: dict) -> str:
    L = [f"# Phase 2 decision (hurricane-matthew macro-F1 only)", "", f"Written {d['written']}.", ""]
    for k, e in d["settings"].items():
        L += [f"## {k}", "", "| variant | seed 0 | seed 1 | seed 2 | mean | sd |", "|---|---|---|---|---|---|"]
        for v, s in e["scores"].items():
            if s["n"] == 0:
                continue
            sd = s["seeds"]
            L.append(f"| {v} | " + " | ".join(f"{sd[str(i)]:.4f}" if str(i) in sd else "-" for i in SEEDS)
                     + f" | {s['mean']:.4f} | " + (f"{s['sd']:.4f}" if s["sd"] is not None else "-") + " |")
        L += ["", "| candidate | reference | verdict |", "|---|---|---|"]
        for c, r in e["candidates"].items():
            L.append(f"| {c} | {r['reference']} | {r['verdict']} |")
        L += [""] + [f"- {n}" for n in e["notes"]]
        if "combination" in e:
            L.append(f"- combination of {', '.join(e['combination']['members'])}: "
                     + e["combination"].get("verdict", e.get("status", "")))
        L += [f"- **choice for {k}: {e['choice']}**", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = decide(Path(a.runs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(d, indent=1))
    out.with_suffix(".md").write_text(to_md(d), encoding="utf-8")
    print(to_md(d))


if __name__ == "__main__":
    main()
