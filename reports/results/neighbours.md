# Neighbour context (TECHNICAL_NOTES 31.23, 31.24, 31.26)

The idea comes from our own discussion (Karim Zarzour): damage clusters in space, so the neighbours of a
building carry evidence. The strongest published leave-one-event-out result on xBD (Hasan and Yeum, 2026)
builds on this: GPS building graphs with disaster-conditioned graph attention take pooled macro-F1 from
0.433 (patch-only) to 0.503.

## Version 1: blend each building's prediction with its tile-mates' average (no training)

| lambda (weight on the neighbours) | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| Matthew macro-F1, michael models (mean of 3 seeds) | **0.303** | 0.301 | 0.298 | 0.294 | 0.288 |

Decision (Matthew): **not kept** for michael. Every step of smoothing is worse. The Michael test agrees
(report only): with lambda 0.1 the ensemble scores 0.447 vs 0.452, -0.006 [-0.010, -0.001]; with 0.3, 0.431;
with 0.5, 0.382.

### Fires (TECHNICAL_NOTES 31.26, decided 13 Dec 2026, 19:02 Beirut)

| lambda (weight on the neighbours) | 0 | 0.1 | 0.2 | 0.3 | 0.5 |
|---|---|---|---|---|---|
| Matthew macro-F1, fires models `p1b_base_fires_s*` (mean of 3 seeds) | **0.293** | 0.293 | 0.292 | 0.292 | 0.289 |

Per seed, lambda 0 vs 0.1: 0.277 vs 0.278, 0.298 vs 0.297, 0.305 vs 0.304.

Decision (Matthew): **not kept** for the fires. lambda* = 0.1, difference -0.0004 against a margin of
0.0145 (2/3 seeds above the lambda = 0 mean); condition (a) of rule 31.2 fails. The official fires number
(0.410) does not change.

Fires test (report only, decided after the rule; santa-rosa-wildfire + socal-fire, 20,000 buildings,
596 tiles; 3-seed ensemble of the same selection models, no TTA; paired tile bootstrap, 1000 resamples):

| | lambda 0 | lambda 0.1 | difference [95% CI] |
|---|---|---|---|
| macro-F1 (4 classes) | 0.379 | 0.380 | +0.0016 [+0.0004, +0.0027] |
| 3-class macro-F1 (minor + major merged) | | | +0.0026 [+0.0009, +0.0045] |
| F1 no-damage (n = 15,761) | 0.880 | 0.885 | |
| F1 minor-damage (n = 147) | 0.003 | 0.003 | |
| F1 major-damage (n = 95) | 0.033 | 0.033 | |
| F1 destroyed (n = 3,997) | 0.599 | 0.599 | |

Reading: on the fires test the smoothing gives a very small gain (+0.002), all of it from the no-damage
class (more undamaged buildings are called undamaged: no-damage recall 0.857 -> 0.868). Minor and major, the
classes we want to improve, do not move. Matthew did not see this gain, so it is one more case where
Matthew and the test disagree on a change of about 0.01 or less (val_protocol.md). Michael went the
other way (-0.006). We do not change anything on the basis of a test number.

Why a fixed blend does not help where the paper's graph does (our reading, not tested):
- Our crops already include the surroundings (1.5x the building), so some neighbourhood evidence is
  already in each prediction.
- A fixed average pulls every building toward the tile's majority prediction, usually "no damage". That
  erases exactly the minority classes we want to improve (on Michael, minor and major F1 both drop;
  on the fires they do not move).
- The paper *learns* how much each neighbour matters (attention), at a scale that depends on disaster
  type, from neighbours' image features rather than their final guesses. A fixed rule cannot do that,
  which motivates version 2: a small learned graph layer on frozen image features.
