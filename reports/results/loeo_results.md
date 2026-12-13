# Leave-one-event-out sweep (TECHNICAL_NOTES 31.7; pre-declared, chooses nothing)

The configuration was fixed before any run: early fusion, ResNet-18, 64 px crops, 12 epochs + SWA 9-12,
seed 0. Each of our 10 disasters is held out once and the other 9 are used for training (checked in
every `results.json`: the held-out disaster is never in training). One code version: d90fb46.

| | 4-class macro-F1 | 3-class macro-F1 |
|---|---|---|
| **pooled over all 10 held-out events** (85,273 buildings) | **0.411** | 0.525 |
| mean of the 10 per-event scores | 0.342 | |

Pooled per-class F1: no-damage 0.762, minor 0.185, major 0.144, destroyed 0.552.

| held-out event | n | 4-class | 3-class | support (no / minor / major / destroyed) |
|---|---|---|---|---|
| palu-tsunami | 10000 | 0.472 | 0.465 | 8196 / 0 / 180 / 1624 |
| santa-rosa-wildfire | 10000 | 0.455 | 0.619 | 7215 / 64 / 44 / 2677 |
| hurricane-michael | 10000 | 0.398 | 0.502 | 6527 / 2288 / 854 / 331 |
| socal-fire | 10000 | 0.392 | 0.518 | 8546 / 83 / 51 / 1320 |
| guatemala-volcano | 682 | 0.366 | 0.493 | 639 / 9 / 9 / 25 |
| hurricane-florence | 6120 | 0.366 | 0.447 | 4689 / 132 / 1245 / 54 |
| hurricane-matthew | 10000 | 0.306 | 0.405 | 1932 / 4950 / 1461 / 1657 |
| midwest-flooding | 8471 | 0.275 | 0.349 | 8128 / 149 / 119 / 75 |
| hurricane-harvey | 10000 | 0.250 | 0.337 | 5002 / 1203 / 3623 / 172 |
| mexico-earthquake | 10000 | 0.142 | 0.188 | 9957 / 35 / 6 / 2 |

## Comparison with the literature (level only, no CI)

A 2026 leave-one-event-out study on xBD reports a pooled 4-class macro-F1 of **0.433** for a patch-only
model and **0.503** for its full model (kNN building graph, k = 16, with disaster-type conditioning); with
disaster conditioning alone it reports 0.460 (their Table 3, checked in the paper on 12 Dec). Our pooled
0.411 comes from the same kind of patch-only model. The setups differ: they freeze the patch encoder and
train graph and classifier heads, and their exact event list and building counts must be checked in the
paper (*to verify: whether they use Tier 3*). We use 10 events capped at 10,000 buildings each, one seed
and our own crop protocol. So the two pooled numbers are close but not strictly comparable. (Our Tier 3 experiment, `tier3_results.md`, adds +0.12 on Michael.)

Note on per-event scores: macro-F1 averages over 4 classes even when a class barely exists in the
held-out event (Mexico has 43 damaged buildings out of 10,000), so the per-event mean (0.342) is
dragged down by such events. The pooled number counts every building once.
