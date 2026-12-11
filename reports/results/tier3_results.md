# Tier 3 data experiment, T1 (TECHNICAL_NOTES 31.12 / 31.15)

The only change is the training data: the 10 original disasters plus 9 more from xBD Tier 3. For the
fires setting, woolsey-fire is left out because it is the same fire as the socal-fire test set.
Everything else is the same as the Phase 1 reference: Matthew held out for validation, 12 epochs +
SWA, seeds 0-2, same code (d0794bc). The decision uses Matthew only (rule 31.2). Test results are
reported but never used to decide.

## Decision (Matthew macro-F1)

| setting | reference (Phase 1) | T1 (+ Tier 3) | difference | margin | seeds above ref. mean | verdict |
|---|---|---|---|---|---|---|
| michael (C6 ordinal) | 0.275 +- 0.012 | **0.303 +- 0.015** | +0.028 | 0.015 | 3/3 | **kept -> T2** |
| fires (base) | 0.293 +- 0.015 | 0.262 +- 0.008 | -0.032 | 0.015 | 0/3 | not kept |

## Test (report only; 3-seed ensembles, no TTA; paired tile bootstrap, T1 minus reference)

| setting | reference | T1 | macro-F1 diff [95% CI] | damage-F1 diff | 3-class diff |
|---|---|---|---|---|---|
| michael | 0.340 | **0.461** | **+0.121 [+0.103, +0.138]** | +0.232 [+0.204, +0.261] | +0.129 [+0.110, +0.149] |
| fires | 0.379 | **0.446** | +0.067 [+0.053, +0.083] | +0.028 [-0.019, +0.066] | +0.091 [+0.073, +0.111] |

Per-class F1 on test, ensemble (reference -> T1; support):
- michael: no-damage 0.794 -> 0.808 (6527), **minor 0.080 -> 0.369** (2288), **major 0.104 -> 0.249** (854),
  destroyed 0.382 -> 0.416 (331).
- fires: no-damage 0.880 -> 0.947 (15761), minor 0.003 -> 0.013 (147), major 0.033 -> 0.037 (95),
  destroyed 0.599 -> 0.786 (3997).

## What it means

- **More disasters helped far more than any model change.** None of the 9 model changes moved Matthew
  by more than +0.013. Adding Tier 3 moved it by +0.028 on Michael. On the Michael test set, macro-F1
  rose by 0.12 and minor-damage F1 rose almost fivefold. The tornadoes (wind damage) and Nepal (many
  minor and major buildings) are the likely reasons.
- **Fires: validation and test disagree.** On Matthew (a hurricane) the fire model got worse with Tier 3.
  On the fire test set it got clearly better (+0.067; the CI excludes zero). The rule follows Matthew, so
  Tier 3 is not kept for fires and no T2 is trained for them. The disagreement is itself a finding:
  a hurricane is a poor stand-in for wildfires when choosing a fire model. We report it rather than
  override the rule after seeing the test numbers.
- Fires minor/major remain near zero (only 147 / 95 test buildings). The fire gains come from
  no-damage and destroyed.

## T2: full-data Michael model (Tier 3 + Matthew in training)

Ensemble + TTA test macro-F1 **0.470** (single seeds 0.459 +- 0.007). That is +0.065 [+0.050, +0.079]
over the official 10-disaster model (0.405) and +0.011 [-0.003, +0.026] over T1. Minor-damage F1 is
0.425 and major-damage F1 is 0.280. Details are in `final_results.md`; numbers are in `tier3_t2.json`.
