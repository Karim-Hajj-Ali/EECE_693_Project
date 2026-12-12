# Neighbour context (TECHNICAL_NOTES 31.23-31.24)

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
with 0.5, 0.382. The fires decision follows.

Why a fixed blend fails where the paper's graph works (our reading, not tested):
- Our crops already include the surroundings (1.5x the building), so some neighbourhood evidence is
  already in each prediction.
- A fixed average pulls every building toward the tile's majority prediction, usually "no damage". That
  erases exactly the minority classes we want to improve (minor and major F1 both drop).
- The paper *learns* how much each neighbour matters (attention), at a scale that depends on disaster
  type, from neighbours' image features rather than their final guesses. A fixed rule cannot do that,
  which motivates version 2: a small learned graph layer on frozen image features.
