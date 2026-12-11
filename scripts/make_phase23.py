"""Job lists for the combination (Phase 2) and the final models (Phase 3) from the decision JSON.

    python scripts/make_phase23.py --decision reports/results/phase2_decision.json --repo <checkout B>
        --out-dir scripts/jobs

TECHNICAL_NOTES 31.2 / 31.3 / 31.9. Final models: hurricane-matthew back in training (default tile
split, the tiles are only logged), 12 epochs + SWA 9-12, seeds 0-2, no selection.
"""

import argparse
import json
from pathlib import Path

BASE = {"michael": "post_only", "fires": "early"}
ARGS = {"c2inv": "--class-weights inverse",
        "c1hz": "--context {DATA}\\context_hazard.csv --context-features generic --context-dropout 0.3",
        "c1hznp": "--context {DATA}\\context_hazard.csv --context-features generic --context-dropout 0.3 --context-noperim",
        "mask96": "--mask",
        "r50": "--backbone resnet50",
        "c5focal": "--loss focal --focal-gamma 2.0",
        "c6ord": "--ordinal",
        "c7photo": "--photometric 0.1",
        "c8clahe": "--clahe"}
CLASH = [("c5focal", "c6ord"), ("c7photo", "c1hz"), ("c7photo", "c1hznp"), ("c8clahe", "c1hz"), ("c8clahe", "c1hznp")]


def resolve(members: list[str], scores: dict) -> tuple[list[str], list[str]]:
    keep, notes = list(members), []
    for a, b in CLASH:
        if a in keep and b in keep:
            lose = a if scores[a]["mean"] < scores[b]["mean"] else b
            keep.remove(lose)
            notes.append(f"{a} and {b} cannot be combined; dropped {lose} (lower Matthew mean, 31.9)")
    return keep, notes


def config(members: list[str]) -> tuple[str, str]:
    shards = "crops96" if "mask96" in members else "crops64"
    return shards, " ".join(ARGS[m] for m in members)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--decision", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    d = json.loads(Path(a.decision).read_text())
    out = Path(a.out_dir)
    hdr = [f"#repo={a.repo}", f"#require={a.repo}\\TESTS_PASSED.txt", "name;model;setting;seed;shards;epochs;extra"]
    combo, final, notes = list(hdr), list(hdr), []
    for k, e in d["settings"].items():
        if e.get("choice") is None and "combination" in e:          # combination still to be trained
            members, n = resolve(e["combination"]["members"], e["scores"])
            notes += [f"{k}: {x}" for x in n]
            if len(members) >= 2:
                shards, extra = config(members)
                for s in (0, 1, 2):
                    combo.append(f"p2_combo_{k}_s{s};{BASE[k]};{k};{s};{shards};12;--swa-last 4 "
                                 f"--val-disasters hurricane-matthew --diag-tile-val {extra}".rstrip())
            continue
        ch = e["choice"]
        members = [] if ch == "base" else (ch.split(":", 1)[1].split("+") if ch.startswith("combo:") else [ch])
        members, n = resolve(members, e["scores"])
        notes += [f"{k}: {x}" for x in n]
        shards, extra = config(members)
        for s in (0, 1, 2):
            final.append(f"p3_final_{k}_s{s};{BASE[k]};{k};{s};{shards};12;--swa-last 4 {extra}".rstrip())
    if len(combo) > len(hdr):
        (out / "phase2_combo.csv").write_text("\r\n".join(combo) + "\r\n")
    if len(final) > len(hdr):
        (out / "phase3_final.csv").write_text("\r\n".join(final) + "\r\n")
    print("\n".join(notes) or "no clashes")
    print(f"combination jobs: {len(combo) - len(hdr)}, final jobs: {len(final) - len(hdr)}")


if __name__ == "__main__":
    main()
