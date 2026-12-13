# Validation on hurricane-matthew vs tile validation

New runs: matthew is the validation disaster and never trained on; the epoch is chosen on matthew. The old 10% val tiles are kept out of training and only **recorded**. Old runs: tile validation with matthew in training (reports/results/seeds_*.json). Test = michael or the two fires, never used to choose anything. Values are mean ± sd over seeds.

## michael

| model | seeds new / old | matthew val | tile val (recorded) | **test** (epoch by matthew) | test, 3 classes | test if tiles chose the epoch | old: tile val | old: test | epochs chosen by matthew |
|---|---|---|---|---|---|---|---|---|---|
| post_only | 3 / 3 | 0.243 ± 0.008 | 0.678 ± 0.003 | **0.315 ± 0.053** | 0.439 ± 0.028 | 0.340 ± 0.010 | 0.762 ± 0.030 | 0.362 ± 0.017 | 1, 9, 8 |
| early | 3 / 3 | 0.238 ± 0.001 | 0.684 ± 0.013 | **0.300 ± 0.010** | 0.408 ± 0.024 | 0.307 ± 0.011 | 0.777 ± 0.030 | 0.373 ± 0.015 | 7, 1, 8 |
| siamese | 3 / 3 | 0.244 ± 0.004 | 0.689 ± 0.015 | **0.290 ± 0.016** | 0.389 ± 0.019 | 0.303 ± 0.007 | 0.779 ± 0.034 | 0.359 ± 0.011 | 1, 7, 2 |

Test buildings per class: no-damage 6527, minor-damage 2288, major-damage 854, destroyed 331. 3 classes = no damage / damaged (minor + major) / destroyed, macro-F1 over the three.

Model ranking (means over seeds):

- test: post_only (0.315) > early (0.300) > siamese (0.290)
- matthew val: siamese (0.244) > post_only (0.243) > early (0.238)  (different order from test)
- tile val (recorded): siamese (0.689) > early (0.684) > post_only (0.678)  (different order from test)
- old runs, test: early (0.373) > post_only (0.362) > siamese (0.359)
- old runs, tile val: siamese (0.779) > early (0.777) > post_only (0.762)

Run level (9 runs): Spearman(matthew val, test) = -0.67, Spearman(tile val, test) = -0.80; old runs (9): Spearman(tile val, test) = +0.43.

Choosing the epoch inside the same 9 runs: same epoch in 2, matthew's choice scores higher on test in 2, the tiles' in 5; mean test difference (matthew - tiles) -0.015.

## fires

| model | seeds new / old | matthew val | tile val (recorded) | **test** (epoch by matthew) | test, 3 classes | test if tiles chose the epoch | old: tile val | old: test | epochs chosen by matthew |
|---|---|---|---|---|---|---|---|---|---|
| post_only | 3 / 3 | 0.279 ± 0.011 | 0.656 ± 0.015 | **0.280 ± 0.030** | 0.375 ± 0.041 | 0.289 ± 0.023 | 0.702 ± 0.024 | 0.359 ± 0.023 | 4, 1, 2 |
| early | 3 / 3 | 0.316 ± 0.010 | 0.652 ± 0.021 | **0.345 ± 0.002** | 0.462 ± 0.006 | 0.351 ± 0.014 | 0.708 ± 0.029 | 0.371 ± 0.019 | 7, 4, 6 |
| siamese | 3 / 3 | 0.280 ± 0.013 | 0.669 ± 0.018 | **0.359 ± 0.040** | 0.481 ± 0.053 | 0.383 ± 0.010 | 0.719 ± 0.025 | 0.407 ± 0.006 | 3, 6, 4 |

Test buildings per class: no-damage 15761, minor-damage 147, major-damage 95, destroyed 3997. 3 classes = no damage / damaged (minor + major) / destroyed, macro-F1 over the three.

Model ranking (means over seeds):

- test: siamese (0.359) > early (0.345) > post_only (0.280)
- matthew val: early (0.316) > siamese (0.280) > post_only (0.279)  (different order from test)
- tile val (recorded): siamese (0.669) > post_only (0.656) > early (0.652)  (different order from test)
- old runs, test: siamese (0.407) > early (0.371) > post_only (0.359)
- old runs, tile val: siamese (0.719) > early (0.708) > post_only (0.702)

Run level (9 runs): Spearman(matthew val, test) = +0.17, Spearman(tile val, test) = +0.22; old runs (9): Spearman(tile val, test) = +0.07.

Choosing the epoch inside the same 9 runs: same epoch in 0, matthew's choice scores higher on test in 3, the tiles' in 6; mean test difference (matthew - tiles) -0.013.

## No floods in training (old setup: tile validation, matthew in training), michael test

| model | with floods (per seed) | without floods (per seed) | per-seed difference | mean difference |
|---|---|---|---|---|
| post_only | s0 0.380, s1 0.345, s2 0.360 | s0 0.378, s1 0.363, s2 0.336 | s0 -0.002, s1 +0.018, s2 -0.024 | -0.003 |
| siamese | s0 0.358, s1 0.349, s2 0.371 | s0 0.370, s1 0.361, s2 0.373 | s0 +0.012, s1 +0.013, s2 +0.002 | +0.009 |

## Final model and refit epochs (rule fixed before the results)

Per setting: the best mean matthew macro-F1; if a cheaper model is within one seed-sd of it, the cheapest such model (post_only, then early, then siamese). Refit epochs = median of that model's matthew-chosen epochs in this setting. The refit trains on all training disasters, matthew included.

| setting | model | matthew val | epochs chosen on matthew | median |
|---|---|---|---|---|
| michael | early | 0.238 ± 0.001 | 7, 1, 8 | 7 |
| michael | post_only **(chosen)** | 0.243 ± 0.008 | 1, 9, 8 | 8 |
| michael | siamese | 0.244 ± 0.004 | 1, 7, 2 | 2 |
| fires | early **(chosen)** | 0.316 ± 0.010 | 7, 4, 6 | 6 |
| fires | post_only | 0.279 ± 0.011 | 4, 1, 2 | 2 |
| fires | siamese | 0.280 ± 0.013 | 3, 6, 4 | 4 |

- michael: best on matthew siamese; within one sd: post_only, siamese; chosen **post_only**, refit 8 epochs.
- fires: best on matthew early; within one sd: early; chosen **early**, refit 6 epochs.

> The refit rule above (median epoch chosen on Matthew) was **replaced on 10 Dec** by a fixed epoch rule:
> 12 epochs + SWA of epochs 9-12 (TECHNICAL_NOTES 30). The epochs Matthew picked per run were noise (epoch 1
> in several runs, flat curves), so Matthew is now used only to compare configurations (mean of 3 seeds).

## Can Matthew (or the tiles) rank the final-phase candidates? (added 12 Dec, after all Phase 1 runs)

Each row is a configuration, averaged over 3 seeds and trained with 12 epochs + SWA (Phase 1, Matthew
held out). Spearman rank correlation with the test macro-F1 across the configurations:

| setting | configurations | Matthew vs test | tiles vs test | spread of the test means |
|---|---|---|---|---|
| michael | 11 | -0.31 | +0.05 | 0.341 - 0.373 |
| fires | 12 | -0.22 | +0.10 | 0.343 - 0.400 |

Between model changes that differ by 0.01-0.03, **neither validation ranks them like the test**.
The differences are smaller than how much a score shifts from one disaster to another, so no single
held-out disaster can separate them reliably. This is also why the Phase 2 rule demands a margin over
the seed spread and 2-of-3 seeds: it keeps us from chasing noise. In practice it rejected 16 of the 17
candidate/setting pairs.

**A big change is detected, at least for the matching disaster type.** Adding the 9 Tier 3 disasters
(TECHNICAL_NOTES 31.12/31.15):

| setting | Matthew change | test change (paired tile bootstrap, 95% CI) | do they agree? |
|---|---|---|---|
| michael (hurricane test) | +0.028 (3/3 seeds) | +0.121 [+0.103, +0.138] | yes |
| fires (wildfire test) | -0.032 (0/3 seeds) | +0.067 [+0.053, +0.083] | **no** |

Matthew is a hurricane. It validates the hurricane model well, but it is a poor stand-in for wildfires:
on Matthew, the fire model looked worse when trained with more data, while on the real fire test it
got clearly better. By our rule, Tier 3 is still *not* kept for fires, because a decision cannot be
reversed after seeing the test. The lesson for future work: **validate each test type on a held-out
disaster of the same type** (for example a held-out fire for the fire model), which xBD with Tier 3 now
allows (Pinery or Portugal).
