# Multimodal plan: adding non-image data to building damage assessment

Status: **plan only, nothing implemented** (2026-11-02). Every source below was opened or queried
by us on 2026-11-02. Where we could not confirm something, we say so instead of guessing.

## 1. Why, and the question we want to answer

Our image models generalise poorly to unseen disasters (michael: validation macro-F1 ≈ 0.80 vs test
0.35-0.37; fires: 0.73 vs 0.36-0.40, see `TECHNICAL_NOTES.md`). Context the images don't show directly
(how dense the settlement is, what the buildings are) might help. Question: **does a context layer
that existed before the disaster improve damage classification on a held-out disaster, beyond the
images alone?**

## 2. The time rule

A layer can only be used if it could not "know" about the disaster. We separate two dates:

- **Reference date:** the time the layer describes. **Rule: it must be before the event start of
  every disaster it's used for.**
- **Production date:** when the layer was produced or published. A layer produced after the event can
  still describe an earlier time (e.g. a "2015" population grid produced in 2023), but it may use
  inputs from after the event. We record it and flag every case.

Event dates (xBD paper, Table 1) and our image capture dates (from the label JSONs). Note that the
events are **not all 2017-2018**: matthew is 2016 and midwest-flooding is 2019.

| disaster | event dates (xBD Table 1) | pre images | post images |
|----------|---------------------------|------------|-------------|
| hurricane-matthew | Sep 28 - Oct 10, 2016 | 2013-01-05 .. 2013-06-09 | 2016-10-01 .. 2016-10-11 |
| hurricane-harvey | Aug 17 - Sep 2, 2017 | 2017-02-16 | 2017-08-31 |
| mexico-earthquake | Sep 19, 2017 | 2017-01-04 .. 2017-06-15 | 2017-09-20 |
| santa-rosa-wildfire | Oct 8-31, 2017 | 2017-05-21 .. 2017-06-21 | 2017-10-11 |
| guatemala-volcano | Jun 3, 2018 | 2018-02-05 | 2018-06-22 |
| hurricane-florence | Sep 10-19, 2018 | 2018-04-06 .. 2018-08-23 | 2018-09-18 .. 2018-09-20 |
| palu-tsunami ("Indonesia Tsunami") | Sep 18, 2018 | 2016-10-25 .. 2018-02-20 | 2018-10-01 |
| hurricane-michael | Oct 7-16, 2018 | 2017-10-05 .. 2017-11-29 | 2018-10-13 |
| socal-fire (= Woolsey, see note) | Nov 9-28, 2018 | 2018-10-23 | 2018-11-14 |
| midwest-flooding | Jan 3 - May 31, 2019 | 2019-01-26 | 2019-05-30 .. 2019-05-31 |

Notes: xBD's Table 1 has no event called "socal-fire". We take it to be the Woolsey fire: the imagery
dates match, and the bounding box of the socal-fire tiles (lon −118.940..−118.711, lat 34.013..34.191)
lies inside the extent of the NIFC Woolsey 2018 perimeter (lon −118.997..−118.648, lat 34.007..34.243).
The tile extent is a box check, not a polygon overlap. Matthew's earliest post image (2016-10-01) falls
only 3 days into the event window (Sep 28 - Oct 10), so some "post" images may predate the storm's
arrival at that location; we haven't investigated this. The midwest-flooding pre images
(2019-01-26) are *after* the event start in Table 1 (Jan 3), so the event window there is ambiguous.

The strict cut-off for any layer used in leave-one-disaster-out experiments is therefore the
**earliest event, 2016-09-28** (matthew), or a per-disaster cut-off if layers are built per disaster.

## 3. Linking each building to a location

- Each building in the xBD label JSONs has a geographic polygon in `features.lng_lat` (WKT, lon/lat)
  and the same `uid` as our crops. Checked on `hurricane-michael_00000000_post_disaster.json`.
- Image geotransforms: `D:\dataset\xview_geotransforms.json.tgz`, extracted to
  `D:\xbd_geo\xview_geotransforms.json`. It has 22,068 entries keyed by image file name, each a GDAL
  geotransform in WGS84 (EPSG:4326), about 4.5e-6° per pixel. We use it for tile extents (Section 5).
- Plan: add `lon`, `lat` (polygon centroid from `lng_lat`) to `index.csv` and carry them into the
  crop shards. This is a small change to `index.py` / `crops.py`.

## 4. Candidate layers

| layer | coverage | reference time | production / last update | verdict |
|-------|----------|----------------|--------------------------|---------|
| **GHSL GHS-POP R2015A** (population per cell, 250 m / 1 km, Mollweide) | global, all 10 disasters | 1975, 1990, 2000, **2015** | released **2016** (see note); still downloadable, marked "OBSOLETE RELEASE" | **use, epoch 2015**: the only global layer we found that was *published* before 9 of 10 events |
| GHSL GHS-POP R2023A (100 m) | global | epochs 1975-2020 every 5 years, projections 2025/2030 | issued **2023-05-08**; uses UN WPP 2022 figures | robustness check only (finer, but produced after all events) |
| GHSL GHS-POP R2019A | global | 1975, 1990, 2000, 2015 | issued 2019-06-28; "update of the product released in 2016" | not needed |
| GHSL GHS-BUILT-S R2023A (built-up surface) | global | 1975-2030 | "derived from Sentinel2 composite and Landsat"; which input feeds which epoch **not verified** | only after checking per-epoch inputs |
| WorldPop Global1 (2000-2020, 100 m / 1 km, unconstrained) | "all countries of the World" | yearly | folder `Global_2000_2020/` dated 2020-02-10; UN adjustment uses WPP 2019, i.e. produced after all events | not usable under the publication rule |
| WorldPop "Individual countries" (alpha v2, 100 m; 2010/2015/2020) | GTM, IDN, MEX, HTI only; **no USA folder** (404) | 2010 / 2015 / 2020 | stated "DATE OF PRODUCTION": Guatemala April 2014, Indonesia October 2014, Mexico Jan 2015, **Haiti November 2016** | covers only 3 events with a pre-event publication; can't replace GHSL |
| OpenStreetMap via ohsome API | global, but before the events <3% of xBD buildings for 6 of 10 disasters (Section 5) | any past date (full history from 2007-10-08) | snapshot is truly what existed at that date | not a main modality: too sparse and uneven |
| FEMA USA Structures | US only | footprints have **no stated as-of date** | data.gov: "Last Updated: April 01, 2025" | **exclude** (see below) |
| USACE National Structure Inventory | US (stated as "for the United States") | versions 2019, 2022, 2026; a 2015 base layer is mentioned | 2022 version "created" June 2022 | **exclude** (US only) |
| xBD image metadata (off-nadir angle, sun elevation, GSD, capture dates) | all tiles | the images themselves | shipped with xBD | optional control variables |

**Publication dates of the population layers (checked 2026-11-02 on the providers' sites).**

- *GHS-POP R2015A* (JRC catalogue: "GHS-POP R2015A - GHS population grid, derived from GPW4,
  multitemporal (1975, 1990, 2000, 2015) - OBSOLETE RELEASE", doi:10.2905/JRC.B18KT1G). Method:
  "Residential population estimates for target years 1975, 1990, 2000 and 2015 provided by CIESIN
  GPWv4 were disaggregated from census or administrative units to grid cells, informed by the
  distribution and density of built-up as mapped in the [GHSL] per corresponding epoch". The catalogue
  page shows **no issued date**. Evidence for the release date: (i) the R2019A catalogue page calls
  itself "an update of the product released in 2016"; (ii) on the JRC open-data server the R2015A
  epoch folders are dated 2016-10-28 (the zip files themselves 2019-05-30, a later re-upload).
  So R2015A was published in 2016. That's before the 9 events from Aug 2017 onwards, but **for
  hurricane-matthew (Sep 28 - Oct 10, 2016) the order is unresolved**; the folder date suggests after.
- **We did not find a GHSL population release published before 2016.**
- *WorldPop:* the global 2000-2020 series was produced after the events (above). The older
  per-country releases state their production dates in their readme files; three predate their
  event (Guatemala, Indonesia, Mexico), Haiti (Nov 2016) does not, and there is no USA release in that
  archive, so the 6 US disasters aren't covered.

**Decision:** use **GHS-POP R2015A, epoch 2015, 250 m**. Both its reference year and its publication
predate every event except possibly matthew. Matthew is only a *training* disaster in our two test
settings, so the layer can't leak information about a *test* disaster; we flag matthew anyway and
report one run with matthew's GHSL features masked as missing. R2023A (100 m, published 2023) is kept
as a robustness check.

**Why FEMA USA Structures is excluded.** Its catalogue entry gives a last update of April 2025 and
no date for the imagery the footprints were extracted from. If footprints come from post-event imagery,
destroyed buildings may be missing and rebuilt ones present, which leaks the label. It is also US only.
We would only use it with a footprint vintage provably before each event; we did not find one.

**US-only sources break leave-one-disaster-out.** FEMA and NSI can't cover hurricane-matthew (Haiti),
palu-tsunami (Indonesia), mexico-earthquake or guatemala-volcano, i.e. 4 of 10 disasters. A model that
needs these features couldn't be trained or tested consistently across all disasters, so we prefer
global layers.

**OSM tag hygiene.** If OSM tags are used, take the snapshot dated the day before the event start and
drop any damage- or state-related tags even if present then (`damage=*`, `building=ruins|collapsed|
destroyed|damaged`, lifecycle prefixes `destroyed:*`, `demolished:*`, `abandoned:*`, `disused:*`,
`was:*`, `ruins=*`). Use only stable descriptive tags (`building=<type>`, `building:levels`,
`building:material`, `roof:material`, `roof:shape`).

## 5. How sparse was OpenStreetMap before each disaster?

Measured with `python -m xbd_damage.osm_coverage` (2026-11-02, ohsome API v1.10.4). For every xBD
tile that contains labelled buildings, we take the tile's geographic box from the geotransforms and
count OSM building polygons (`building=* and building!=no and geometry:polygon`) as they existed
**one day before the event start**, 60 days after and 365 days after. We compare with the number of
buildings xBD labels in the same tiles. Results: `reports/results/osm_coverage.{csv,json}`.

| disaster | tiles | xBD buildings | OSM day before | OSM +60 d | OSM +365 d | OSM before / xBD | of pre-event OSM: with `building:levels` / typed (`building`≠`yes`) / material or roof tag |
|----------|-------|---------------|----------------|-----------|------------|------------------|------------------------------------------------------------------------------------------|
| guatemala-volcano | 17 | 682 | 643 | 712 | 716 | 0.94 | 0% / 0% / 0% |
| hurricane-florence | 301 | 6,120 | 14 | 14 | 95 | 0.002 | 29% / 79% / 0% (of 14) |
| hurricane-harvey | 297 | 22,725 | 421 | 6,443 | 6,696 | 0.019 | 2% / 16% / 2% |
| hurricane-matthew | 219 | 13,155 | 3,078 | 14,121 | 14,174 | 0.23 | 19% / 15% / 18% |
| hurricane-michael | 333 | 22,454 | 421 | 18,478 | 18,479 | 0.019 | 13% / 54% / 0% |
| mexico-earthquake | 120 | 32,196 | 743 | 2,212 | 3,737 | 0.023 | 23% / 55% / 0.3% |
| midwest-flooding | 243 | 8,471 | 146 | 169 | 301 | 0.017 | 8% / 42% / 0.7% |
| palu-tsunami | 111 | 30,993 | 25,138 | 28,040 | 28,109 | 0.81 | 0% / 0.04% / 0% |
| santa-rosa-wildfire | 219 | 12,897 | 123 | 936 | 1,041 | 0.010 | 2% / 80% / 0% |
| socal-fire | 381 | 10,101 | 8,768 | 8,768 | 8,768 | 0.87 | 0.01% / 91% / 0% |
| **all** | 2,241 | 159,794 | 39,495 | | | 0.25 | |

(Harvey and michael both give exactly 421 pre-event buildings. We re-queried harvey with a different
request size and an earlier date, 2017-07-16, and got 421 again. These are different areas with
different tag mixes, so it's a coincidence.)

What this shows:

- **Before the event, OSM had less than 3% of the buildings for 6 of 10 disasters** (florence 0.2%,
  santa-rosa 1.0%, midwest 1.7%, harvey 1.9%, michael 1.9%, mexico 2.3%). Only palu (81%), socal (87%)
  and the small guatemala set (94%) were well mapped. matthew had 23%.
- **Mapping surged right after several events,** which is exactly what we must not use: within 60
  days michael went from 421 to 18,478 buildings (×44), harvey ×15, santa-rosa ×7.6, matthew ×4.6,
  mexico ×3.0. We don't know who did the mapping (we didn't check changeset tags), but the timing shows
  post-event OSM data reflects the response to the disaster.
- **Where buildings exist, attributes are rare.** `building:levels` is on 0-29% of pre-event buildings
  (0% for palu, whose 25k buildings are bare outlines). Material/roof tags are essentially absent
  except matthew (18%).
- Caveats: counts are per tile box, so buildings crossing tile borders count twice, and tile boxes
  can include unlabelled areas. The ratio is a coarse coverage indicator, not a building-by-building match.

**Conclusion for the plan:** pre-event OSM is too sparse and too uneven to be a main modality. At most
it could become a "how well mapped was this area" feature, which itself mostly encodes *which
disaster* this is. That's why we don't propose it as modality 1.

## 6. Proposal: one modality first, GHSL population density (late fusion)

**Why GHSL:** it is global (all 10 disasters, so leave-one-disaster-out still works), the R2015A
release both describes 2015 and was published in 2016, before 9 of 10 events (Section 4). It has a
citable DOI and is one raster to sample. OSM is too sparse (Section 5) and the US inventories are
US-only or post-dated.

**Features per building** (sampled at the centroid from `lng_lat`, reprojected to World Mollweide,
GHS-POP **R2015A** epoch 2015, 250 m grid):

1. `log1p(pop)` of the 250 m cell containing the building;
2. `log1p` of the population summed over a 3x3 cell window (~750 m) and a 5x5 window (~1.25 km);
3. a missing-value flag (cells outside the grid or NoData; also used to mask matthew in the check above).

Optionally `log1p(built-up surface)` from GHS-BUILT-S 2015, once its per-epoch inputs and
publication date are checked. Robustness check: rerun with GHS-POP R2023A epoch 2015 (100 m).

**Model (late fusion):**

```
pre/post crops ──> CNN (ResNet-18, as now) ──> image embedding (512, or the siamese head input)
GHSL features (d≈4) ──> MLP: Linear(d,32)-ReLU-Dropout-Linear(32,32)-ReLU ──> 32-d context embedding
[image embedding ; context embedding] ──> classification head (4 classes)
```

- **Modality dropout:** during training, with probability 0.3 per sample, zero the context vector
  and set the missing flag. The model then can't rely only on context, and it degrades gracefully
  when context is missing at test time.
- **Normalisation:** standardise with training-disaster statistics. Variant: per-disaster rank
  normalisation (percentile within the disaster), which removes "which region is this" information.
  It only uses the test disaster's unlabeled inputs, not its labels.
- Same training settings as the image models (seed, epochs, batch 64, `--upsample 128`, `sqrt` weights).

**Experiments (with/without ablation):**

| run | input | purpose |
|-----|-------|---------|
| A | images only (existing post_only / siamese) | reference |
| B | images + GHSL (late fusion, modality dropout) | does context help? |
| C | GHSL features only (gbdt and the MLP alone) | how much damage is predictable from density alone (shortcut check) |
| D | model B with context zeroed / shuffled at test time | does B actually use the context? (same method as our pre-image ablation) |

Settings: michael held out and both fires held out. **3 seeds per model** (planned for the final
report), plus a paired tile-level bootstrap (`xbd_damage.compare`). Success = B beats A on macro-F1
across seeds with a bootstrap interval excluding 0, *and* D shows a drop.

**Risks:**
- **Shortcut learning:** density differs strongly between disasters and regions, so it can act as a
  "which disaster is this" feature that doesn't transfer. Run C and the rank-normalised variant check this.
- **Resolution:** 100 m cells are coarser than single buildings; neighbours share the same value.
- **Publication date vs matthew:** R2015A was published in 2016, possibly after matthew. Handled with
  the masked-matthew run.
- **Coarser grid:** 250 m in R2015A vs 100 m in R2023A; the R2023A check shows whether resolution matters.

**Implementation steps (when approved):** (1) add lon/lat to the index and shards; (2) download the
GHS-POP R2015A epoch-2015 250 m file (~1.0 GB zip, global) into `D:\xbd_work\ghsl\`; (3) sample features per
building into a side table keyed by `uid`; (4) extend `datasets.py` to return the feature vector and
`models.py` with the fusion head; (5) runs A-D. Needs a raster reader (e.g. `rasterio`) as a new dependency.

## 7. Second extension: hazard intensity (per hazard type)

Hazard layers describe the event itself, so they can't predate it. The time rule here becomes: use
only what was **available at assessment time** (operational products), and flag reanalysed "hindsight"
versions.

| hazard | source | what we verified | time caveat |
|--------|--------|------------------|-------------|
| hurricanes (harvey, florence, michael, matthew) | NOAA NHC HURDAT2 best track | "six-hourly information on the location, maximum winds, central pressure, and (beginning in 2004) size" | best track is post-analysis; real-time advisories exist in the NHC archive. Features: distance to track, max wind at closest approach |
| earthquakes (mexico; palu) | USGS ShakeMap | both events have a ShakeMap product: M 7.1 Puebla 2017-09-19 (us2000ar20) and M 7.5 Palu 2018-09-28 (us1000h3p4) | the version served today is from the ShakeMap **atlas, updated 2020-07-10**, a later reanalysis, not the near-real-time map |
| wildfires (santa-rosa, socal) | NIFC Interagency Fire Perimeter History | WOOLSEY 2018, CAL FIRE, 89,551 acres, date 2018-11-20; TUBBS 2017, CAL FIRE (infrared), 36,702 acres, date 2017-11-01 | final perimeters dated after the post images (Woolsey) and possibly mapped partly from damage. **Leakage risk.** Inside/outside the perimeter may nearly equal "destroyed or not" |
| floods (florence, harvey, midwest), tsunami, volcano | not checked | — | xBD itself has "environmental factor" polygons (smoke, fire, flood water, pyroclastic flow, lava), but they are drawn on the post image, so they are image-derived |

The santa-rosa-wildfire tiles extend further south than the Tubbs perimeter's extent (tiles down to
lat 38.405 vs 38.469), so that disaster probably includes other fires as well. Not yet checked.

## 8. Related work we checked

- **xBD dataset:** Gupta et al., "xBD: A Dataset for Assessing Building Damage from Satellite Imagery",
  arXiv:1911.09296 (2019). Source of the event dates and the environmental-factor annotations.
- **Russo, Tapete, Ullo, Gamba (2026)**, "A Deep Learning Framework for Rapid Building Damage Detection
  through Multimodal Data Fusion: Application to the 2025 Myanmar Earthquake", ISPRS Annals XI-3-2026,
  927-934, doi:10.5194/isprs-annals-XI-3-2026-927-2026. Fuses post-event SAR, optical imagery and OSM
  building footprints ("building geometry as a spatial prior"); the abstract page doesn't mention xBD
  or hazard-intensity inputs.
- In our (limited) web search we **did not find** a published study that fuses xBD imagery with
  hazard intensity (track distance, shaking, fire perimeters) or with population density. That doesn't
  mean none exists.

## 9. Sources (opened / queried 2026-11-02)

- xBD paper: https://arxiv.org/abs/1911.09296 (HTML version https://arxiv.org/html/1911.09296v1)
- ohsome API v1 (metadata queried: version 1.10.4, history 2007-10-08 to 2026-07-27): https://api.ohsome.org/v1/metadata ;
  project README (v2 is a rewrite): https://github.com/GIScience/ohsome-api
- GHS-POP R2023A: https://data.jrc.ec.europa.eu/dataset/2ff68a52-5b5b-4a22-8f40-c41da8332cfe ;
  citation: Schiavina, Freire, Carioli, MacManus, *GHS-POP R2023A - GHS population grid multitemporal
  (1975-2030)*, European Commission JRC, doi:10.2905/2FF68A52-5B5B-4A22-8F40-C41DA8332CFE.
  GHSL how-to-cite page: https://human-settlement.emergency.copernicus.eu/GHSLhowToCite.php
  (reference publication: Pesaresi et al. 2024, Int. J. Digital Earth 17(1), doi:10.1080/17538947.2024.2390454)
- GHS-POP R2019A: https://data.jrc.ec.europa.eu/dataset/0c6b9751-a71f-4062-830b-43c9f432370f
- GHS-POP R2015A: https://data.jrc.ec.europa.eu/dataset/jrc-ghsl-ghs_pop_gpw4_globe_r2015a (doi:10.2905/JRC.B18KT1G);
  files and folder dates: https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GPW4_GLOBE_R2015A/
- WorldPop file server (folder dates; per-country readmes with "DATE OF PRODUCTION"):
  https://data.worldpop.org/GIS/Population/ and e.g.
  https://data.worldpop.org/GIS/Population/Individual_countries/HTI/Haiti_100m_Population.txt (also IDN, MEX, GTM)
- GHS-BUILT-S R2023A product page: https://human-settlement.emergency.copernicus.eu/ghs_buS2023.php
- WorldPop Global1 archive: https://hub.worldpop.org/Global1_2000-2020 ; methods: https://www.worldpop.org/methods/populations/
- FEMA USA Structures: https://catalog.data.gov/dataset/usa-structures (hub page https://gis-fema.hub.arcgis.com/pages/usa-structures did not render)
- USACE NSI technical documentation: https://www.hec.usace.army.mil/confluence/nsi/technicalreferences/2022/technical-documentation
  and https://www.hec.usace.army.mil/confluence/nsi/technicalreferences/latest/technical-documentation
- NOAA HURDAT2: https://www.nhc.noaa.gov/data/#hurdat
- USGS event API: https://earthquake.usgs.gov/fdsnws/event/1/query?eventid=us2000ar20&format=geojson and `eventid=us1000h3p4`
- NIFC perimeter history (ArcGIS REST): https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/InterAgencyFirePerimeterHistory_All_Years_View/FeatureServer/0
- Russo et al. 2026: https://isprs-annals.copernicus.org/articles/XI-3-2026/927/2026/

Not verified (could not load): GHSL Data Package 2023 PDF (too large for our fetcher), CAL FIRE FRAP
page (HTTP 403). Not stated by the provider: an exact issue date for GHS-POP R2015A.

## 10. Data downloaded for the second modality (2026-11-13)

All of it is in `data/ext/` (git-ignored, about 170 MB). Feature extraction is the next step (week 2).

| layer | source | what we have | time rule |
|---|---|---|---|
| elevation | AWS Terrain Tiles ("skadi" format, SRTM-based, 1 arc-second), `s3.amazonaws.com/elevation-tiles-prod/skadi/` | 17 one-degree tiles covering every building in our crops (`data/ext/dem/*.hgt.gz`) | **passes.** The files on S3 are dated 29 April 2016, before all 10 disasters. Terrain also doesn't change on these time scales. |
| hurricane track and wind | NOAA NCEI IBTrACS v04r01, North Atlantic CSV (57.6 MB) | 6-hourly position, max wind, radius of max wind and wind radii for matthew (94 points), harvey (141), florence (156), michael (74) | **caveat.** These are the final best tracks, which NHC revises after the season. Positions and intensities were also published in real time in the advisories, and usually differ only a little, but strictly speaking the final numbers were not available on the day. We will say this in the report and check that results don't change when we add small random errors to the track. |
| fire perimeters | NIFC InterAgencyFirePerimeterHistory_All_Years_View (ArcGIS feature service, GeoJSON query by bounding box and year) | santa-rosa 2017: 12 perimeters incl. Tubbs and Nuns; socal 2018: 33 perimeters incl. the Woolsey fire area (`data/ext/fire/*.geojson`) | **caveat.** Final mapped perimeters (field `DATE_CUR` = mapping date). Rough perimeters exist during a fire, but the final ones come after containment. Also, a perimeter is close to "where it burned", so it is almost a label proxy for the fires. Still realistic (responders do get perimeters), but we have to show what it adds on top of the images and say this clearly. |

Planned features per building (same late-fusion pipeline, missing flag + modality dropout so a
hazard layer can be missing for disaster types it doesn't apply to):

- elevation, local slope, elevation relative to the surrounding 1 km (low spots flood first), and
  for coastal disasters the distance to the coast;
- hurricanes: distance to the track at closest approach, max wind at that time, which side of the
  track the building is on (the right side of a hurricane is usually worse), and whether the building
  is inside the radius of maximum wind;
- fires: signed distance to the nearest perimeter edge (negative inside).
