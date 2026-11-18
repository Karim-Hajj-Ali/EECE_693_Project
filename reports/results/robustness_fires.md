| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| post_only | 0.359 ± 0.023 | 0.310 ± 0.020 | 15.5% | Gaussian noise (60.4%) |
| early | 0.371 ± 0.019 | 0.344 ± 0.035 | 16.5% | Gaussian noise (29.1%) |
| siamese | 0.408 ± 0.006 | 0.385 ± 0.010 | 18.1% | Gaussian noise (47.0%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| post_only | 0.352 | 0.320 | 0.145 | 0.223 |
| early | 0.214 | 0.162 | 0.244 | 0.272 |
| siamese | 0.264 | 0.213 | 0.064 | 0.185 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| post_only | 0.356 | 0.035 | 0.102 | 0.001 | 0.000 | 100.0% |
| early | 0.367 | 0.100 | 0.061 | 0.026 | 0.000 | 98.6% |
| siamese | 0.401 | 0.099 | 0.153 | 0.012 | 0.000 | 98.5% |
