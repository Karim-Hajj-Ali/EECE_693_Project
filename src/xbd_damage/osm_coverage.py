"""How complete was OpenStreetMap *before* each disaster? (investigation for the multimodal plan)

For every xBD tile of a disaster, the tile's geographic box (from the xView2 geotransforms) is sent to
the ohsome API, which counts OSM buildings as they were at given dates (full-history snapshots):
one day before the event start, 60 days after and 365 days after. The pre-event count is compared with
the number of buildings xBD labels in the same tiles, and we count how many pre-event OSM buildings
carry attributes that could be used as features.

Only tile boxes (no building data) are sent to the public API.

Usage:
    python -m xbd_damage.osm_coverage --index D:/xbd_work/index.csv \
        --geotransforms D:/xbd_geo/xview_geotransforms.json --out reports/results/osm_coverage
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from .utils import save_json

OHSOME = "https://api.ohsome.org/v1/elements/count/groupBy/boundary"

# Event start dates from Table 1 of the xBD paper (Gupta et al., arXiv:1911.09296). socal-fire is taken
# to be the Woolsey fire (Table 1: Nov 9-28, 2018; imagery: pre 2018-10-23, post 2018-11-14).
EVENT_START = {
    "guatemala-volcano": "2018-06-03", "hurricane-florence": "2018-09-10", "hurricane-harvey": "2017-08-17",
    "hurricane-matthew": "2016-09-28", "hurricane-michael": "2018-10-07", "mexico-earthquake": "2017-09-19",
    "midwest-flooding": "2019-01-03", "palu-tsunami": "2018-09-18", "santa-rosa-wildfire": "2017-10-08",
    "socal-fire": "2018-11-09",
}

FILTERS = {
    "buildings": "building=* and building!=no and geometry:polygon",
    "with_levels": "building=* and building!=no and geometry:polygon and building:levels=*",
    "typed": "building=* and building!=no and building!=yes and geometry:polygon",
    "with_material_or_roof": ("building=* and building!=no and geometry:polygon and "
                              "(building:material=* or roof:material=* or roof:shape=*)"),
}


def tile_bbox(geotransform: list[float], width: int = 1024, height: int = 1024) -> tuple[float, float, float, float]:
    """GDAL geotransform (x0, px_w, 0, y0, 0, px_h) -> (min_lon, min_lat, max_lon, max_lat)."""
    x0, pw, _, y0, _, ph = geotransform
    xs, ys = (x0, x0 + width * pw), (y0, y0 + height * ph)
    return min(xs), min(ys), max(xs), max(ys)


def snapshot_dates(event_start: str) -> dict[str, str]:
    d = dt.date.fromisoformat(event_start)
    return {"pre_event": str(d - dt.timedelta(days=1)), "plus_60d": str(d + dt.timedelta(days=60)),
            "plus_365d": str(d + dt.timedelta(days=365))}


def ohsome_count(bboxes: dict[str, tuple], times: list[str], flt: str, retries: int = 3,
                 chunk: int = 40) -> dict[str, float]:
    """Sum over tiles of the OSM element count per timestamp (``chunk`` tiles per request)."""
    totals = {t: 0.0 for t in times}
    items = list(bboxes.items())
    for i in range(0, len(items), chunk):
        body = urllib.parse.urlencode({
            "bboxes": "|".join(f"{k}:{b[0]:.7f},{b[1]:.7f},{b[2]:.7f},{b[3]:.7f}" for k, b in items[i:i + chunk]),
            "time": ",".join(times), "filter": flt}).encode()
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(urllib.request.Request(OHSOME, data=body), timeout=300) as r:
                    res = json.load(r)
                break
            except Exception:  # pragma: no cover - network
                if attempt == retries - 1:
                    raise
                time.sleep(10)
        for group in res["groupByResult"]:
            for v in group["result"]:
                totals[v["timestamp"][:10]] += v["value"]
    return totals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True, help="building index CSV (all buildings, uncapped)")
    ap.add_argument("--geotransforms", required=True)
    ap.add_argument("--out", required=True, help="output prefix (.json and .csv)")
    args = ap.parse_args()

    gt = json.loads(Path(args.geotransforms).read_text())
    idx = pd.read_csv(args.index, usecols=["tile_id", "disaster"])
    rows, report = [], {"source": OHSOME, "filters": FILTERS, "event_start": EVENT_START, "disasters": {}}
    for disaster, g in idx.groupby("disaster"):
        tiles = g.tile_id.unique()
        boxes = {t.rsplit("_", 1)[-1]: tile_bbox(gt[f"{t}_post_disaster.png"][0])
                 for t in tiles if f"{t}_post_disaster.png" in gt}
        dates = snapshot_dates(EVENT_START[disaster])
        res = {"tiles_with_buildings": int(len(tiles)), "tiles_queried": len(boxes),
               "xbd_buildings": int(len(g)), "dates": dates, "counts": {}}
        for name, flt in FILTERS.items():
            times = list(dates.values()) if name == "buildings" else [dates["pre_event"]]
            c = ohsome_count(boxes, times, flt)
            res["counts"][name] = {k: c[v] for k, v in dates.items() if v in c}
            print(f"  {disaster} {name}: {c}", flush=True)
        b = res["counts"]["buildings"]
        row = {"disaster": disaster, "event_start": EVENT_START[disaster], "tiles": len(boxes),
               "xbd_buildings": len(g), "osm_pre": b["pre_event"], "osm_plus_60d": b["plus_60d"],
               "osm_plus_365d": b["plus_365d"], "osm_pre_per_xbd": b["pre_event"] / len(g)}
        for name in ("with_levels", "typed", "with_material_or_roof"):
            row[f"pre_{name}_frac"] = res["counts"][name]["pre_event"] / b["pre_event"] if b["pre_event"] else 0.0
        report["disasters"][disaster] = res
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
    save_json(report, Path(args.out).with_suffix(".json"))
    pd.DataFrame(rows).to_csv(Path(args.out).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main()
