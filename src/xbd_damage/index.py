"""Build a one-row-per-building index (CSV) from a raw xBD directory.

Usage:
    python -m xbd_damage.index --root data/xbd --out data/index.csv
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .labels import read_post_label
from .utils import tqdm


def build_index(root: str | Path) -> pd.DataFrame:
    root = Path(root)
    label_files = sorted(root.glob("*/labels/*_post_disaster.json"))
    if not label_files:
        raise FileNotFoundError(
            f"no */labels/*_post_disaster.json files under {root}. "
            "Expected the xBD layout: <root>/<train|tier3|hold|test>/{images,labels}/"
        )
    rows = []
    for lf in tqdm(label_files, desc="reading labels"):
        rows.extend(asdict(b) for b in read_post_label(lf))
    df = pd.DataFrame(rows)
    df["w"] = df["x1"] - df["x0"]
    df["h"] = df["y1"] - df["y0"]
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="xBD root containing train/ tier3/ hold/ test/")
    ap.add_argument("--out", default="data/index.csv")
    args = ap.parse_args()

    df = build_index(args.root)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"{len(df):,} buildings from {df.tile_id.nunique():,} tiles, "
          f"{df.disaster.nunique()} disasters -> {args.out}")


if __name__ == "__main__":
    main()
