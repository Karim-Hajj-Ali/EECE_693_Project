| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| post_only | 0.380 ± 0.000 | 0.276 ± 0.000 | 28.9% | Gaussian noise (69.4%) |
| early | 0.362 ± 0.000 | 0.298 ± 0.000 | 21.3% | Gaussian noise (57.8%) |
| siamese | 0.358 ± 0.000 | 0.294 ± 0.000 | 19.8% | Gaussian noise (42.9%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| post_only | 0.241 | 0.364 | 0.569 | 0.582 |
| early | 0.211 | 0.093 | 0.569 | 0.790 |
| siamese | 0.152 | 0.157 | 0.666 | 0.746 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| post_only | 0.373 | 0.024 | 0.071 | 0.000 | 0.000 | 100.0% |
| early | 0.357 | 0.073 | 0.049 | 0.030 | 0.000 | 100.0% |
| siamese | 0.361 | 0.081 | 0.130 | 0.015 | 0.000 | 100.0% |
