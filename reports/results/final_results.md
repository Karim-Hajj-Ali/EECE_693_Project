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
