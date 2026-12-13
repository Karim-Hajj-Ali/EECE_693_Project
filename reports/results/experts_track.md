# Experts track (Michael only, Tier 3 data, Matthew held out): TECHNICAL_NOTES 31.16-31.19

These are extra experiments. They do not change the official numbers (0.405 / 0.410). Every step was written
down before it ran, and Matthew decides with the 31.2 rule. Test results are reported but never used to decide.

## Step 1: two views (whole 1.5x crop + centre 1.2x window) vs one view, same 96 px crops

| | Matthew macro-F1 (3 seeds) | test, single seeds | test, 3-seed ensemble |
|---|---|---|---|
| R96 (one view) | **0.303 +- 0.007** (0.303 / 0.295 / 0.310) | 0.447 +- 0.014 | 0.452 |
| TV (two views) | 0.285 +- 0.008 (0.278 / 0.285 / 0.293) | 0.461 +- 0.009 | 0.474 |

Decision: **not kept** (Matthew -0.018, 0/3 seeds above the reference). On the test set (report only), TV - R96 =
+0.022 [+0.007, +0.038]. Per-class F1 (TV vs R96): minor 0.368 vs 0.355, major 0.284 vs 0.274, destroyed
0.441 vs 0.373 (supports 2288 / 854 / 331).

Possible reasons (not tested):
- The close-up is the same pixels as the centre of the wide crop. A median building is about 26 x 26 pixels
  in the original imagery (about 0.8 m ground sampling distance, as stated in Hasan and Yeum 2026, Sec. 4.1), so the 96 px crop is already enlarged, and the second view adds
  magnification, not detail.
- Batch-norm statistics are shared between two zoom levels.
- Roof texture shifts more between disasters than context does.
- Same training length as the single view, with nothing tuned.

Matthew and Michael disagree on this small difference, as they did for the fire model with Tier 3.

## Steps 2-3: wind expert and before + after images (TECHNICAL_NOTES 31.17, 31.19, 31.20)

Each mixture averages its models' probabilities. Matthew scores are per seed; test scores are 3-seed
ensembles with no TTA. Reference for any mixture of two models = two generalists (R96, different seeds).

| step | candidate | Matthew: candidate vs reference | verdict | Michael test, cand. - ref. [95% CI] |
|---|---|---|---|---|
| 2 | generalist + wind expert | **0.316 vs 0.297** (+0.019, 3/3 seeds) | **kept** | **+0.012 [+0.004, +0.020]** |
| 3a | before + after model alone | 0.267 vs 0.303 (-0.035, 0/3) | not kept | +0.028 [+0.008, +0.049] |
| 3b | after-only + before/after model | 0.274 vs 0.297 (-0.023, 0/3) | not kept | +0.031 [+0.016, +0.046] |
| 3c | all three | not run (needs 2 and 3b) | | |

Test per-class F1 (reference two generalists: no 0.807, minor 0.355, major 0.274, destroyed 0.373; 3-class 0.555):
- generalist + wind expert: no 0.803, **minor 0.386**, major 0.275, destroyed 0.394; 3-class 0.570
- before + after alone: no 0.809, minor 0.393, **major 0.327**, destroyed 0.393; 3-class 0.588
- after-only + before/after: no 0.818, minor 0.377, major 0.312, **destroyed 0.425**; 3-class 0.589

## What the experts track shows

- **The wind expert works, and validation and test agree on it.** A copy of the generalist fine-tuned for
  3 epochs on hurricanes and tornadoes, averaged with the generalist, beats two generalists on Matthew
  (all 3 seeds) and on Michael (+0.012, CI above zero). Minor-damage F1 rises 0.355 -> 0.386. Matthew is a
  hurricane, so here the validation disaster matches the expert's type. This is the setup where our
  validation is trustworthy.
- **The before image helps on Michael but not on Matthew.** Adding the pre-disaster image (alone or mixed)
  raises the Michael test by about 0.03, with the CI above zero, and major-damage F1 by about 0.05. On
  Matthew it is worse in every seed. By our rule it is not kept. One plausible reason (not tested): pre/post
  alignment and acquisition differences vary from event to event, so whether the pre image helps depends
  on the event. With one validation disaster we cannot tell which event is typical.
- **Across the project, Matthew and the test disagreed on 5 changes**: the ordinal head C6 (Matthew up, test
  down), the fires with Tier 3, two views, before + after alone and before + after mixed. They agreed on
  Tier 3 for Michael and on the wind expert, where the change is large or matches Matthew's type. The report's main methodological lesson: one validation
  disaster limits what can be concluded about small changes. A held-out disaster of the same type as the
  test is the minimum.
