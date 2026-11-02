"""Parsing of xBD label files (JSON with WKT building polygons)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Ordinal damage scale used by xBD / xView2 (un-classified buildings are dropped).
DAMAGE_CLASSES = ["no-damage", "minor-damage", "major-damage", "destroyed"]
CLASS_TO_ID = {c: i for i, c in enumerate(DAMAGE_CLASSES)}

POST_SUFFIX = "_post_disaster"
PRE_SUFFIX = "_pre_disaster"

_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_RING = re.compile(r"\(([^()]+)\)")


def parse_wkt_polygon(wkt: str) -> np.ndarray:
    """Return the outer ring of a WKT POLYGON / MULTIPOLYGON as an (n, 2) float array."""
    m = _RING.search(wkt)
    if m is None:
        raise ValueError(f"no coordinate ring found in WKT: {wkt[:60]!r}")
    pts = []
    for pair in m.group(1).split(","):
        nums = _NUM.findall(pair)
        if len(nums) >= 2:
            pts.append((float(nums[0]), float(nums[1])))
    if len(pts) < 3:
        raise ValueError(f"degenerate polygon: {wkt[:60]!r}")
    return np.asarray(pts, dtype=np.float64)


def polygon_area(poly: np.ndarray) -> float:
    """Shoelace area in pixel^2."""
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


@dataclass
class Building:
    tile_id: str
    uid: str
    disaster: str
    disaster_type: str
    sensor: str
    gsd: float
    label: str
    label_id: int
    x0: float
    y0: float
    x1: float
    y1: float
    area: float
    pre_path: str
    post_path: str


def tile_id_from_label(path: Path) -> str:
    return path.stem.replace(POST_SUFFIX, "").replace(PRE_SUFFIX, "")


def read_post_label(label_path: str | Path) -> list[Building]:
    """Read one *_post_disaster.json and return its classified buildings.

    The matching pre/post images are expected in ``<split>/images/`` next to ``<split>/labels/``.
    """
    label_path = Path(label_path)
    with open(label_path) as f:
        data = json.load(f)

    meta = data.get("metadata", {})
    tile = tile_id_from_label(label_path)
    disaster = meta.get("disaster") or tile.rsplit("_", 1)[0]
    img_dir = label_path.parent.parent / "images"
    pre_path = str(img_dir / f"{tile}{PRE_SUFFIX}.png")
    post_path = str(img_dir / f"{tile}{POST_SUFFIX}.png")

    out: list[Building] = []
    for feat in data.get("features", {}).get("xy", []):
        props = feat.get("properties", {})
        if props.get("feature_type", "building") != "building":
            continue
        subtype = props.get("subtype")
        if subtype not in CLASS_TO_ID:  # missing or "un-classified"
            continue
        try:
            poly = parse_wkt_polygon(feat["wkt"])
        except (KeyError, ValueError):
            continue
        out.append(
            Building(
                tile_id=tile,
                uid=str(props.get("uid", f"{tile}-{len(out)}")),
                disaster=disaster,
                disaster_type=str(meta.get("disaster_type", "unknown")),
                sensor=str(meta.get("sensor", "unknown")),
                gsd=float(meta.get("gsd", float("nan"))),
                label=subtype,
                label_id=CLASS_TO_ID[subtype],
                x0=float(poly[:, 0].min()),
                y0=float(poly[:, 1].min()),
                x1=float(poly[:, 0].max()),
                y1=float(poly[:, 1].max()),
                area=polygon_area(poly),
                pre_path=pre_path,
                post_path=post_path,
            )
        )
    return out
