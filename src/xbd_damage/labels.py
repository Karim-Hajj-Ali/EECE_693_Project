"""Parsing of xBD label files (JSON with WKT building polygons)."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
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
    # Location and acquisition metadata (NaN / "" when the label file does not have them).
    # lon/lat = centre of the building's lon/lat polygon, used to join context layers (GHSL).
    lon: float = math.nan
    lat: float = math.nan
    pre_date: str = ""
    post_date: str = ""
    days_between: float = math.nan
    off_nadir_pre: float = math.nan
    off_nadir_post: float = math.nan
    sun_elev_post: float = math.nan
    gsd_pre: float = math.nan


def tile_id_from_label(path: Path) -> str:
    return path.stem.replace(POST_SUFFIX, "").replace(PRE_SUFFIX, "")


def _float(meta: dict, key: str) -> float:
    try:
        return float(meta[key])
    except (KeyError, TypeError, ValueError):
        return math.nan


def _parse_date(value) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None


def lnglat_centres(data: dict) -> dict[str, tuple[float, float]]:
    """uid -> (lon, lat) centre of each building polygon in ``features.lng_lat``.

    The centre is the mean of the ring's vertices (closing vertex dropped). For buildings that are a
    few metres wide this is within a fraction of a metre of the true centroid, far below the 250 m
    grid we sample with it.
    """
    out = {}
    for feat in data.get("features", {}).get("lng_lat", []):
        uid = feat.get("properties", {}).get("uid")
        if uid is None:
            continue
        try:
            ring = parse_wkt_polygon(feat["wkt"])
        except (KeyError, ValueError):
            continue
        if len(ring) > 3 and np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        out[str(uid)] = (float(ring[:, 0].mean()), float(ring[:, 1].mean()))
    return out


def label_path_for(post_image_path: str | Path) -> Path:
    """<split>/images/<tile>_post_disaster.png -> <split>/labels/<tile>_post_disaster.json"""
    p = Path(post_image_path)
    return p.parent.parent / "labels" / (p.stem + ".json")


def read_tile_footprints(label_path: str | Path) -> tuple[dict[str, np.ndarray], list[np.ndarray]]:
    """Pixel polygons of the buildings in one post-disaster label file.

    Returns (classified, all_polys): ``classified`` maps uid -> polygon for the buildings that
    ``read_post_label`` keeps (same uids, including its fallback uid), and ``all_polys`` holds every
    building polygon in the tile, un-classified ones included, because a neighbouring building is in
    the crop whatever its label.
    """
    label_path = Path(label_path)
    with open(label_path) as f:
        data = json.load(f)
    tile = tile_id_from_label(label_path)
    classified: dict[str, np.ndarray] = {}
    all_polys: list[np.ndarray] = []
    for feat in data.get("features", {}).get("xy", []):
        props = feat.get("properties", {})
        if props.get("feature_type", "building") != "building":
            continue
        try:
            poly = parse_wkt_polygon(feat["wkt"])
        except (KeyError, ValueError):
            continue
        all_polys.append(poly)
        if props.get("subtype") in CLASS_TO_ID:
            # same uid rule as read_post_label (the fallback counts classified buildings only)
            uid = str(props.get("uid", f"{tile}-{len(classified)}"))
            classified[uid] = poly
    return classified, all_polys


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

    # the pre-disaster label file only adds acquisition metadata (no damage labels)
    pre_meta = {}
    pre_label = label_path.with_name(f"{tile}{PRE_SUFFIX}.json")
    if pre_label.exists():
        with open(pre_label) as f:
            pre_meta = json.load(f).get("metadata", {})
    pre_dt, post_dt = _parse_date(pre_meta.get("capture_date")), _parse_date(meta.get("capture_date"))
    days_between = (post_dt - pre_dt).total_seconds() / 86400 if pre_dt and post_dt else math.nan
    centres = lnglat_centres(data)
    tile_meta = dict(
        pre_date=pre_dt.date().isoformat() if pre_dt else "",
        post_date=post_dt.date().isoformat() if post_dt else "",
        days_between=days_between,
        off_nadir_pre=_float(pre_meta, "off_nadir_angle"),
        off_nadir_post=_float(meta, "off_nadir_angle"),
        sun_elev_post=_float(meta, "sun_elevation"),
        gsd_pre=_float(pre_meta, "gsd"),
    )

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
        uid = str(props.get("uid", f"{tile}-{len(out)}"))
        lon, lat = centres.get(uid, (math.nan, math.nan))
        out.append(
            Building(
                tile_id=tile,
                uid=uid,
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
                lon=lon,
                lat=lat,
                **tile_meta,
            )
        )
    return out
