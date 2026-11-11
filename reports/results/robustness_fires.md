| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| post_only | 0.339 ± 0.000 | 0.288 ± 0.000 | 12.9% | Gaussian noise (54.8%) |
| early | 0.349 ± 0.000 | 0.305 ± 0.000 | 17.2% | Gaussian noise (39.9%) |
| siamese | 0.403 ± 0.000 | 0.374 ± 0.000 | 17.5% | Gaussian noise (42.8%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| post_only | 0.337 | 0.341 | 0.205 | 0.227 |
| early | 0.259 | 0.191 | 0.240 | 0.251 |
| siamese | 0.248 | 0.188 | 0.073 | 0.207 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| post_only | 0.333 | 0.024 | 0.098 | 0.002 | 0.000 | 100.0% |
| early | 0.347 | 0.069 | 0.045 | 0.019 | 0.000 | 98.3% |
| siamese | 0.398 | 0.088 | 0.170 | 0.003 | 0.000 | 97.8% |
