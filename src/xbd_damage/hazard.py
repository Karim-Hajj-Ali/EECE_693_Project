"""Second context modality: terrain and hazard footprint features per building.

    python -m xbd_damage.hazard features --index data/index.csv --ext data/ext --out data/context_hazard.csv
    python -m xbd_damage.hazard report --context data/context_hazard.csv --shards data/crops \
        --out reports/results/hazard_context

Sources (downloaded into data/ext, time rule in docs/MULTIMODAL_PLAN.md Section 10):
  dem/*.hgt.gz        SRTM-based terrain tiles (AWS Terrain Tiles, files dated April 2016)
  ibtracs/*.csv       NOAA IBTrACS best tracks (final tracks, see the caveat in the plan)
  fire/*.geojson      NIFC fire perimeters (earliest mapped version of each fire)

Features (columns starting with f_, NaN where a layer does not apply):
  f_elev_m          ground elevation at the building
  f_elev_rel1km     elevation minus the mean elevation of the surrounding ~1 km (low spots flood first)
  f_slope_deg       local slope
  f_hz_missing      1 if we have no hazard footprint for this disaster type (flood, quake, volcano, tsunami)
  f_hz_inside       1 if the building is inside the hazard footprint
  f_hz_dist_km      signed distance to the footprint edge, negative inside

The hazard footprint is defined the same way for every hazard type on purpose, so that what the model
learns on hurricanes can carry over to a fire it never saw: for a hurricane it is the area within the
radius of maximum wind along the track, for a wildfire it is the burned perimeter.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

STORMS = {"hurricane-matthew": ("MATTHEW", 2016), "hurricane-harvey": ("HARVEY", 2017),
          "hurricane-florence": ("FLORENCE", 2018), "hurricane-michael": ("MICHAEL", 2018)}
FIRES = {"santa-rosa-wildfire": ("santa_rosa_2017.geojson", {"TUBBS", "NUNS"}),
         "socal-fire": ("socal_2018.geojson", {"WOOLSEY", "HILL"})}
HAZARD_TYPE = {"wind": ["hurricane-matthew", "hurricane-michael"],
               "flood": ["hurricane-harvey", "hurricane-florence", "midwest-flooding"],
               "fire": ["santa-rosa-wildfire", "socal-fire"],
               "other": ["mexico-earthquake", "palu-tsunami", "guatemala-volcano"]}
KM_PER_NMI = 1.852
EARTH_KM = 6371.0
FEATURES = ["f_elev_m", "f_elev_rel1km", "f_slope_deg", "f_hz_missing", "f_hz_inside", "f_hz_dist_km"]


def local_xy(lon, lat, lon0: float, lat0: float):
    """km on a flat plane around (lon0, lat0). Good enough at the scale of one disaster."""
    x = np.radians(np.asarray(lon) - lon0) * EARTH_KM * np.cos(np.radians(lat0))
    y = np.radians(np.asarray(lat) - lat0) * EARTH_KM
    return x, y


# ------------------------------------------------------------------------------------------ terrain
def terrain(lon: np.ndarray, lat: np.ndarray, dem_dir: Path) -> np.ndarray:
    import rasterio

    out = np.full((len(lon), 3), np.nan)
    tla, tlo = np.floor(lat).astype(int), np.floor(lon).astype(int)
    for la, lo in sorted(set(zip(tla, tlo))):
        idx = np.where((tla == la) & (tlo == lo))[0]
        f = dem_dir / f"{'N' if la >= 0 else 'S'}{abs(la):02d}{'E' if lo >= 0 else 'W'}{abs(lo):03d}.hgt.gz"
        if not f.exists():
            print("missing DEM tile", f.name)
            continue
        with rasterio.open(f"/vsigzip/{f.resolve()}") as r:
            z = r.read(1).astype(np.float64)
            T = r.transform
            if r.nodata is not None:
                z[z == r.nodata] = np.nan
        z[z < -500] = np.nan
        px_m = 30.87 * 3600 / (z.shape[0] - 1)  # 1 or 3 arc-second tiles
        k = max(1, int(round(500 / px_m)))  # half window, so the box is ~1 km wide
        col = np.clip(((lon[idx] - T.c) / T.a).astype(int), 1, z.shape[1] - 2)
        row = np.clip(((lat[idx] - T.f) / T.e).astype(int), 1, z.shape[0] - 2)
        ok = ~np.isnan(z)
        S = np.pad(np.where(ok, z, 0.0), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        C = np.pad(ok.astype(float), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        r0, r1 = np.clip(row - k, 0, z.shape[0]), np.clip(row + k + 1, 0, z.shape[0])
        c0, c1 = np.clip(col - k, 0, z.shape[1]), np.clip(col + k + 1, 0, z.shape[1])
        box = lambda A: A[r1, c1] - A[r0, c1] - A[r1, c0] + A[r0, c0]
        mean = box(S) / np.maximum(box(C), 1)
        elev = z[row, col]
        dx = (z[row, col + 1] - z[row, col - 1]) / (2 * px_m * np.cos(np.radians(lat[idx])))
        dy = (z[row - 1, col] - z[row + 1, col]) / (2 * px_m)
        out[idx, 0] = elev
        out[idx, 1] = elev - mean
        out[idx, 2] = np.degrees(np.arctan(np.hypot(dx, dy)))
    return out


# ---------------------------------------------------------------------------------------- hurricanes
def load_tracks(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path, skiprows=[1], low_memory=False,
                    usecols=["SEASON", "NAME", "ISO_TIME", "LAT", "LON", "USA_RMW"])
    t["SEASON"] = pd.to_numeric(t["SEASON"], errors="coerce")
    return t


def hurricane_dist(lon, lat, tracks: pd.DataFrame, name: str, year: int) -> np.ndarray:
    """Signed distance (km) from each building to the edge of the radius-of-maximum-wind swath."""
    g = tracks[(tracks.NAME == name) & (tracks.SEASON == year)].copy()
    g["t"] = pd.to_datetime(g.ISO_TIME).astype("datetime64[ns]").astype("int64")  # newer pandas parses to seconds
    if g.empty:
        raise ValueError(f"no IBTrACS track for {name} {year}")
    rmw = pd.to_numeric(g.USA_RMW, errors="coerce").interpolate().bfill().ffill().to_numpy() * KM_PER_NMI
    tt = np.arange(g.t.min(), g.t.max() + 1, 10 * 60 * 10**9)  # every 10 minutes
    tlat = np.interp(tt, g.t, g.LAT.astype(float))
    tlon = np.interp(tt, g.t, g.LON.astype(float))
    trmw = np.interp(tt, g.t, rmw)
    lon0, lat0 = float(np.mean(lon)), float(np.mean(lat))
    bx, by = local_xy(lon, lat, lon0, lat0)
    tx, ty = local_xy(tlon, tlat, lon0, lat0)
    near = np.hypot(tx, ty) < 800
    best = np.full(len(bx), np.inf)
    for i in range(0, len(bx), 4000):  # chunks keep the distance matrix small
        d = np.hypot(bx[i:i + 4000, None] - tx[near][None], by[i:i + 4000, None] - ty[near][None])
        best[i:i + 4000] = (d - trmw[near][None]).min(1)
    return best


# ------------------------------------------------------------------------------------------- fires
def _rings(geom: dict) -> list[list[np.ndarray]]:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return [[np.asarray(r, dtype=float)[:, :2] for r in p] for p in polys]


def fire_dist(lon, lat, path: Path, names: set[str]) -> np.ndarray:
    """Signed distance (km) to the nearest fire perimeter edge, negative inside the perimeter."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import cKDTree

    earliest: dict = {}
    for f in json.load(open(path))["features"]:
        n = str(f["properties"].get("INCIDENT", "")).upper()
        d = str(f["properties"].get("DATE_CUR") or "99999999")[:8]
        if n in names and (n not in earliest or d < earliest[n][0]):
            earliest[n] = (d, f["geometry"])
    print("  perimeters used:", {n: v[0] for n, v in earliest.items()})
    lon0, lat0 = float(np.mean(lon)), float(np.mean(lat))
    pts = np.c_[local_xy(lon, lat, lon0, lat0)]
    inside = np.zeros(len(pts), bool)
    edge = []
    for _, geom in earliest.values():
        for poly in _rings(geom):
            rings = [np.c_[local_xy(r[:, 0], r[:, 1], lon0, lat0)] for r in poly]
            inside |= MPath(rings[0]).contains_points(pts) & ~np.any(
                [MPath(h).contains_points(pts) for h in rings[1:]] or [np.zeros(len(pts), bool)], axis=0)
            for r in rings:  # densify the boundary to ~20 m so nearest-vertex distance ~ edge distance
                seg = np.diff(r, axis=0)
                n = np.maximum(1, np.ceil(np.hypot(*seg.T) / 0.02).astype(int))
                edge.append(np.concatenate([r[i] + seg[i] * np.linspace(0, 1, n[i], endpoint=False)[:, None]
                                            for i in range(len(seg))]))
    dist, _ = cKDTree(np.concatenate(edge)).query(pts)
    return np.where(inside, -dist, dist)


# ------------------------------------------------------------------------------------------ commands
def cmd_features(a) -> None:
    df = pd.read_csv(a.index, usecols=["tile_id", "uid", "disaster", "lon", "lat"])
    ext = Path(a.ext)
    out = pd.DataFrame({"tile_id": df.tile_id, "uid": df.uid})
    T = terrain(df.lon.to_numpy(), df.lat.to_numpy(), ext / "dem")
    out["f_elev_m"], out["f_elev_rel1km"], out["f_slope_deg"] = T[:, 0], T[:, 1], T[:, 2]
    hz = np.full(len(df), np.nan)
    tracks = load_tracks(next((ext / "ibtracs").glob("*.csv")))
    for dis, g in df.groupby("disaster"):
        idx = g.index.to_numpy()
        if dis in STORMS:
            hz[idx] = hurricane_dist(g.lon.to_numpy(), g.lat.to_numpy(), tracks, *STORMS[dis])
        elif dis in FIRES:
            print(dis)
            hz[idx] = fire_dist(g.lon.to_numpy(), g.lat.to_numpy(), ext / "fire" / FIRES[dis][0], FIRES[dis][1])
    out["f_hz_missing"] = np.isnan(hz).astype(int)
    out["f_hz_inside"] = np.where(np.isnan(hz), np.nan, (hz < 0).astype(float))
    out["f_hz_dist_km"] = np.clip(hz, -100, 300)
    # hazard type, known on the day of the disaster (used only by --context-features generic_type)
    for t, members in HAZARD_TYPE.items():
        out[f"t_{t}"] = df.disaster.isin(members).astype(int)
    out.to_csv(a.out, index=False)
    s = out.assign(disaster=df.disaster).groupby("disaster")[FEATURES].median().round(2)
    print(s.to_string())
    print("saved", a.out, len(out), "buildings")


def cmd_report(a) -> None:
    """Feature-only baseline (like GHSL run C) and per-disaster correlation with damage."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .metrics import summarize
    from .utils import load_shards, save_json

    data = load_shards(a.shards)
    keys = pd.DataFrame({"tile_id": data["tile_id"], "uid": data["uid"], "disaster": data["disaster"], "y": data["y"]})
    m = keys.merge(pd.read_csv(a.context), on=["tile_id", "uid"], how="left")
    res = {"spearman": {}, "feature_only": {}}
    rows = []
    for dis, g in m.groupby("disaster"):
        res["spearman"][dis] = {f: (float(spearmanr(g[f], g.y, nan_policy="omit")[0]) if g[f].notna().sum() > 50
                                    and g[f].nunique() > 1 else None) for f in FEATURES}
        rows.append([dis] + [res["spearman"][dis][f] for f in ("f_elev_m", "f_elev_rel1km", "f_slope_deg", "f_hz_dist_km")]
                    + [round(float(g.f_hz_inside.mean()), 3) if g.f_hz_inside.notna().any() else None])
    lines = ["| disaster | rho elevation | rho rel. elevation | rho slope | rho hazard distance | share inside footprint |",
             "|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join("-" if v is None else (f"{v:+.3f}" if isinstance(v, float) else str(v)) for v in r) + " |"
              for r in rows]
    lines += ["", "| held out | macro-F1 (hazard + terrain only) | F1 no / minor / major / destroyed |", "|---|---|---|"]
    for name, test in (("michael", ["hurricane-michael"]), ("fires", ["santa-rosa-wildfire", "socal-fire"])):
        te = m.disaster.isin(test).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0)
        clf.fit(m.loc[~te, FEATURES], m.y[~te])
        s = summarize(m.y[te].to_numpy(), clf.predict(m.loc[te, FEATURES]))
        res["feature_only"][name] = s
        lines.append(f"| {name} | {s['macro_f1']:.3f} | " + " / ".join(f"{v['f1']:.3f}" for v in s["per_class"].values()) + " |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json(res, a.out + ".json")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("--index", default="data/index.csv")
    f.add_argument("--ext", default="data/ext")
    f.add_argument("--out", default="data/context_hazard.csv")
    r = sub.add_parser("report")
    r.add_argument("--context", default="data/context_hazard.csv")
    r.add_argument("--shards", default="data/crops")
    r.add_argument("--out", default="reports/results/hazard_context")
    a = ap.parse_args()
    cmd_features(a) if a.cmd == "features" else cmd_report(a)


if __name__ == "__main__":
    main()
