# Showcase full-data Michael model (TECHNICAL_NOTES 31.21, result 31.27)

Refit of the validated recipe with hurricane-matthew in training: 96 px crops, 19-disaster data (Tier 3),
post_only + ordinal head, 12 epochs + SWA 9-12 (generalist), plus a wind expert fine-tuned from each
generalist (3 epochs, lr 1e-4, wind disasters only) averaged 50/50. 3 seeds, 4-way flip TTA. Run 13 Dec 2026,
19:23-20:12 Beirut, on the training PC. Nothing was chosen by any score; reported whatever its value.
**It does not replace the official 0.405 or the T2 0.470.**

Test: hurricane-michael, 10,000 buildings, 331 tiles. CIs: paired tile bootstrap, 1000 resamples.

| model (Michael test, ensemble + TTA) | macro-F1 | 3-class | damage-F1 | accuracy | no-damage F1 (6527) | minor F1 (2288) | major F1 (854) | destroyed F1 (331) |
|---|---|---|---|---|---|---|---|---|
| official p3_final (10 disasters, 64 px, C6) | 0.405 | 0.522 | 0.315 | 0.597 | 0.747 | 0.341 | 0.178 | 0.355 |
| T2 (19 disasters, 64 px, C6) | 0.470 | 0.583 | 0.410 | 0.643 | 0.783 | 0.425 | 0.280 | 0.392 |
| showcase generalist alone (19 disasters, 96 px) | 0.465 | 0.578 | 0.401 | 0.638 | 0.776 | 0.436 | 0.264 | 0.384 |
| **showcase: generalist + wind expert** | **0.456** | **0.561** | 0.401 | 0.609 | 0.744 | 0.439 | 0.278 | 0.362 |

| comparison (showcase minus reference) | macro-F1 [95% CI] | 3-class [95% CI] |
|---|---|---|
| vs official p3_final_michael | +0.051 [+0.036, +0.066] | +0.039 [+0.024, +0.056] |
| vs T2 t2_c6ord_michael | -0.014 [-0.024, -0.005] | -0.022 [-0.035, -0.010] |

Confusion matrix of the showcase model (rows true, columns predicted; no / minor / major / destroyed):

| | no | minor | major | destroyed |
|---|---|---|---|---|
| no (6527) | 4444 | 1924 | 66 | 93 |
| minor (2288) | 766 | 1356 | 139 | 27 |
| major (854) | 178 | 483 | 183 | 10 |
| destroyed (331) | 28 | 127 | 74 | 102 |

Reading: more data (Tier 3) is again what lifts Michael (+0.05 over the official model). The wind expert, kept
on Matthew when Matthew was held out (31.20), does not add here: it moves buildings from no-damage to minor.
The 96 px refit lands slightly below the 64 px T2. These are test numbers only and decide nothing. T2 row recomputed from its
test_probs_tta.npz on the PC (matches the 0.470 in tier3_results.md).
