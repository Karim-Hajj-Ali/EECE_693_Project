| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| siamese | 0.403 ± 0.000 | 0.374 ± 0.000 | 17.5% | Gaussian noise (42.8%) |
| siamese_ctx | 0.379 ± 0.000 | 0.375 ± 0.000 | 13.8% | Gaussian noise (45.2%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| siamese | 0.248 | 0.188 | 0.073 | 0.207 |
| siamese_ctx | 0.321 | 0.231 | 0.096 | 0.161 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| siamese | 0.398 | 0.088 | 0.170 | 0.003 | 0.000 | 97.8% |
| siamese_ctx | 0.377 | 0.086 | 0.109 | 0.006 | 0.000 | 97.6% |
