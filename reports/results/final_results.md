# Final results (Phase 3, TECHNICAL_NOTES 31.3 / 31.14)

Test disasters were never used to choose anything. Official number = 3-seed ensemble + 4-way flip TTA.
CIs: paired tile bootstrap (1000 resamples, whole tiles), final minus reference, same test buildings.

## michael (post-only ResNet-18 + ordinal head (C6), Matthew in training)

| | macro-F1 (4 cl.) | damage-F1 | 3-class macro-F1 | accuracy | ordinal MAE | ECE |
|---|---|---|---|---|---|---|
| single seed (mean +- sd) | 0.392 +- 0.003 | 0.305 | 0.503 | 0.581 | 0.535 | 0.246 |
| 3-seed ensemble | **0.400** | 0.306 | 0.515 | 0.595 | 0.513 | 0.181 |
| **ensemble + TTA (official)** | **0.405** | 0.315 | 0.522 | 0.597 | 0.509 | 0.171 |

Per class (official model): no-damage F1 0.747 (n=6527), minor-damage F1 0.341 (n=2288), major-damage F1 0.178 (n=854), destroyed F1 0.355 (n=331)
3-class view: no-damage F1 0.747 (n=6527), damaged F1 0.463 (n=3142), destroyed F1 0.355 (n=331)

| reference | reference macro-F1 | final - reference: macro-F1 [95% CI] | damage-F1 | 3-class |
|---|---|---|---|---|
| base, Matthew as validation (Phase 1), ens.+TTA | 0.366 | +0.039 [+0.021, +0.056] | +0.093 [+0.060, +0.120] | +0.050 [+0.030, +0.069] |
| C6 ordinal, Matthew as validation (Phase 1), ens.+TTA | 0.341 | +0.064 [+0.046, +0.083] | +0.168 [+0.137, +0.201] | +0.078 [+0.057, +0.098] |
| old best: post_only, old protocol (ensemble) (reported number, no paired CI) | 0.362 | +0.043 (level only) | | |

## fires (early-fusion ResNet-18 (base), Matthew in training)

| | macro-F1 (4 cl.) | damage-F1 | 3-class macro-F1 | accuracy | ordinal MAE | ECE |
|---|---|---|---|---|---|---|
| single seed (mean +- sd) | 0.393 +- 0.017 | 0.041 | 0.525 | 0.746 | 0.473 | 0.137 |
| 3-seed ensemble | **0.407** | 0.037 | 0.545 | 0.779 | 0.412 | 0.050 |
| **ensemble + TTA (official)** | **0.410** | 0.034 | 0.551 | 0.787 | 0.394 | 0.032 |

Per class (official model): no-damage F1 0.890 (n=15761), minor-damage F1 0.011 (n=147), major-damage F1 0.042 (n=95), destroyed F1 0.697 (n=3997)
3-class view: no-damage F1 0.890 (n=15761), damaged F1 0.065 (n=242), destroyed F1 0.697 (n=3997)

| reference | reference macro-F1 | final - reference: macro-F1 [95% CI] | damage-F1 | 3-class |
|---|---|---|---|---|
| base, Matthew as validation (Phase 1), ens.+TTA | 0.380 | +0.031 [+0.022, +0.040] | +0.023 [-0.008, +0.052] | +0.036 [+0.024, +0.048] |
| old best: early fusion, old protocol (ensemble) (reported number, no paired CI) | 0.393 | +0.018 (level only) | | |

## What the numbers say (read with care)

- The final models beat both the Phase 1 base (same code, Matthew held out for validation) and the old best.
  The paired CIs exclude zero for 4-class and 3-class macro-F1 in both settings.
- **On Michael, C6 on its own did not help on the test set.** In Phase 1 (Matthew held out),
  C6 scored 0.341 vs 0.366 for the base. Matthew chose C6 and we keep that choice (rule 1), but most of
  the final model's gain comes from putting hurricane-matthew, a second hurricane, into training.
  This is the clearest sign in the project that *which disasters are in training* matters more than
  the model changes. The Tier 3 experiment (31.12) tests this directly.
- Fires: minor (n=147) and major (n=95) stay near F1 = 0. The 4-class gain comes from no-damage and
  destroyed; the 3-class "damaged" F1 is 0.065. With so few examples, these per-class numbers are very noisy.
- The "val macro-F1" of 0.62-0.76 in the p3_final results.json is an in-distribution tile split
  (Matthew is in training, so there is no out-of-distribution validation). It is not comparable to
  the Matthew scores of Phase 1, and it is not an "impossible result".

## Where the errors are: minor and major (official models, ensemble + TTA)

Confusion matrices (rows = true class, columns = predicted; no / minor / major / destroyed):

| michael | no | minor | major | destroyed |
|---|---|---|---|---|
| **no** (6527) | **4888** | 1354 | 104 | 181 |
| **minor** (2288) | 1271 | **845** | 119 | 53 |
| **major** (854) | 358 | 361 | **111** | 24 |
| **destroyed** (331) | 40 | 106 | 58 | **127** |

| fires | no | minor | major | destroyed |
|---|---|---|---|---|
| **no** (15761) | **13235** | 1042 | 930 | 554 |
| **minor** (147) | 77 | **8** | 43 | 19 |
| **major** (95) | 22 | 17 | **37** | 19 |
| **destroyed** (3997) | 642 | 256 | 642 | **2457** |

| | michael | fires |
|---|---|---|
| errors that involve minor or major (as the true or the predicted class) | 3808 / 4029 = **94.5 %** | 3067 / 4263 = **71.9 %** |
| of which minor <-> major swaps | 480 (11.9 % of all errors) | 60 (1.4 %) |
| no-damage <-> destroyed swaps | 221 (5.5 %) | 1196 (28.1 %) |
| macro-F1, 4 classes -> 3 classes (minor + major merged) | 0.405 -> **0.522** | 0.410 -> **0.551** |

Reading: almost all errors involve the two middle classes, and merging them raises macro-F1 by
0.12-0.14. The main problem is not minor vs major. It is **where "slightly damaged" starts**:
- On Michael, most errors are no-damage <-> minor (2625 of 4029).
- On the fires, it is no-damage and destroyed buildings wrongly called minor or major (2870 false
  alarms on only 242 true minor/major buildings).

Destroyed vs no-damage, the visually obvious pair, is the smaller problem on Michael. On the fires it
is the second source of errors (1196). The middle classes are also the visually most
ambiguous ones (*to verify: a source on annotator agreement for xBD's middle classes*).

## Full-data model for Michael (Tier 3 + Matthew in training, T2; TECHNICAL_NOTES 31.12 / 31.15)

This is the same configuration as the official Michael model (post-only ResNet-18 + ordinal head,
12 epochs + SWA, 3 seeds), trained on 18 disasters: the 10 original ones minus Michael, plus the 9 from
Tier 3. It was queued because the Tier 3 rule kept Tier 3 for Michael on Matthew. The test was never
used to decide anything.

| | macro-F1 (4 cl.) | damage-F1 | 3-class macro-F1 | accuracy | ordinal MAE | ECE |
|---|---|---|---|---|---|---|
| single seed (mean +- sd) | 0.459 +- 0.007 | | | | | |
| **ensemble + TTA** | **0.470** | 0.410 | 0.583 | 0.643 | 0.427 | 0.120 |

Per class: no-damage 0.783 (n=6527), **minor 0.425** (n=2288), **major 0.280** (n=854), destroyed 0.392 (n=331).

| comparison (paired tile bootstrap) | macro-F1 [95% CI] | damage-F1 | 3-class |
|---|---|---|---|
| vs official 10-disaster model (0.405) | **+0.065 [+0.050, +0.079]** | +0.095 [+0.071, +0.119] | +0.061 [+0.045, +0.077] |
| vs T1 (Tier 3, Matthew held out, 0.459) | +0.011 [-0.003, +0.026] | +0.030 [+0.011, +0.048] | +0.009 [-0.007, +0.025] |

The official number of the project stays 0.405, the 10-disaster model planned from the start
(TECHNICAL_NOTES 31.12). The full-data model is reported next to it as the answer to "what does more
data buy": +0.065 macro-F1 on an unseen hurricane, from data alone. Adding Matthew on top of Tier 3
adds little (+0.011, CI includes 0), as expected once 18 disasters are already in training.
