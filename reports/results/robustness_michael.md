| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| post_only | 0.362 ± 0.017 | 0.273 ± 0.005 | 27.3% | Gaussian noise (68.4%) |
| early | 0.373 ± 0.015 | 0.315 ± 0.015 | 22.1% | Gaussian noise (43.2%) |
| siamese | 0.359 ± 0.011 | 0.299 ± 0.009 | 21.6% | Gaussian noise (52.0%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| post_only | 0.193 | 0.361 | 0.650 | 0.612 |
| early | 0.220 | 0.126 | 0.569 | 0.754 |
| siamese | 0.165 | 0.165 | 0.648 | 0.739 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| post_only | 0.364 | 0.033 | 0.066 | 0.000 | 0.000 | 100.0% |
| early | 0.361 | 0.065 | 0.053 | 0.020 | 0.000 | 100.0% |
| siamese | 0.359 | 0.083 | 0.107 | 0.016 | 0.000 | 100.0% |
