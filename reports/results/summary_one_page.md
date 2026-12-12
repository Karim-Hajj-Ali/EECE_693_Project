# One-page summary: building damage on disasters the model has never seen (xBD)

**Task.** Each building gets a before and an after satellite crop and is classified as no damage, minor,
major or destroyed. The model is always tested on a disaster it never saw during training: hurricane
Michael, or the two California wildfires (Santa Rosa + SoCal). This is harder than the usual random split:
the same model reaches 0.75 macro-F1 on a random split and about 0.40 on an unseen disaster.

**Method, kept honest.** Hurricane Matthew was the only validation disaster. Every rule was written down,
dated, before the runs it decides on (`docs/TECHNICAL_NOTES.md`, sections 29-31). Test disasters were
scored once and never used to choose anything. Everything was run with 3 seeds. Test differences come with
paired tile-bootstrap 95% CIs. Class weights and feature scaling were computed from training disasters only.

**What we tried.** 9 model changes, each against the same base on Matthew: inverse class weights, hazard
context (with and without fire perimeters), footprint mask, ResNet-50, focal loss, ordinal head,
photometric augmentation and CLAHE. Only the ordinal head passed the rule (Michael, by a narrow margin).
None of the 9 moved the Matthew score by more than about 0.013.

**Results (official = 3-seed ensemble + flip TTA).**

| | Michael | Fires |
|---|---|---|
| Phase 1 base (same code, Matthew held out) | 0.366 | 0.380 |
| old best (earlier protocol) | 0.362 | 0.393 |
| **official final model** (10 disasters) | **0.405** (+0.039, CI [+0.021, +0.056]) | **0.410** (+0.031, CI [+0.022, +0.040]) |
| full-data model (+ 9 xBD Tier 3 disasters) | **0.470** (+0.065 over official) | not kept on Matthew (test +0.067 with Tier 3, reported only) |
| 3-class view (minor + major merged), official | 0.522 | 0.551 |

Leave-one-event-out over all 10 disasters (pooled): 0.411. A 2026 study reports 0.433 for a patch-only
model and 0.503 with a building graph (different setup, see `loeo_results.md`).

**Extra experiments on Michael with the Tier 3 data (experts track; each step decided on Matthew).**
Two zoom levels: not kept. A wind expert (the generalist fine-tuned on hurricanes and tornadoes and averaged
with it): **kept**, with Matthew +0.019 in all seeds and test +0.012 [+0.004, +0.020], minor F1 0.355 -> 0.386.
Adding the before image: not kept on Matthew (-0.02 to -0.035), although the Michael test went up by +0.03.

**What we learned.**
1. **Data beats model changes.** Adding 9 more disasters raised Michael's test macro-F1 by 0.12
   (minor-damage F1 0.08 -> 0.37). The 9 model changes together moved Matthew by at most 0.013.
2. **The hard part is the border between "no damage" and "minor".** On Michael, 94.5% of errors involve
   minor or major, mostly no <-> minor (both directions equally). These are the visually most ambiguous
   classes (*to verify: a source on annotator agreement for xBD's middle classes*).
3. **Validate on the right kind of disaster.** Matthew (a hurricane) tracked the hurricane test but not
   the wildfire test, and no single validation disaster could rank model changes that differ by 0.01-0.03.
   Matthew and the test disagreed on 5 changes and agreed on 2: Tier 3 for Michael and the wind expert,
   the cases where the change is large or matches Matthew's type. A margin-based rule kept us from chasing noise.

**Five lines for the presentation.**
1. On a disaster the model has never seen, damage classification drops from 0.75 to about 0.40 macro-F1. That gap is the real problem, and we measured everything on it.
2. With strict rules (one validation disaster, rules written before the runs, 3 seeds, confidence intervals), our final models reach 0.405 (Michael) and 0.410 (fires). Both beat our base and our earlier best, with confidence intervals that exclude zero.
3. Nine model ideas moved validation by at most 0.013; adding nine more disasters moved Michael's test score by 0.12. The bottleneck is the data, not the model.
4. Most remaining errors are buildings on the border between "no damage" and "minor damage", the visually most ambiguous cases.
5. The validation disaster must match the test type: a hurricane validated the hurricane model well but misjudged the wildfire model.
