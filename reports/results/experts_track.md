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
  in the original 0.5 m imagery, so the 96 px crop is already enlarged, and the second view adds
  magnification, not detail.
- Batch-norm statistics are shared between two zoom levels.
- Roof texture shifts more between disasters than context does.
- Same training length as the single view, with nothing tuned.

Matthew and Michael disagree on this small difference, as they did for the fire model with Tier 3.
