| model | clean macro-F1 | colour-matched | mean relative drop (all corruptions) | worst corruption |
|---|---|---|---|---|
| siamese | 0.358 ± 0.000 | 0.294 ± 0.000 | 19.8% | Gaussian noise (42.9%) |
| siamese_ctx | 0.361 ± 0.000 | 0.273 ± 0.000 | 21.0% | Gaussian noise (52.6%) |

| model | clean false alarms | colour-matched false alarms | clean missed damage | colour-matched missed damage |
|---|---|---|---|---|
| siamese | 0.152 | 0.157 | 0.666 | 0.746 |
| siamese_ctx | 0.150 | 0.094 | 0.670 | 0.837 |

| model | clean (subset) | FGSM eps 1/255 | FGSM eps 4/255 | PGD eps 1/255 | PGD eps 4/255 | damage hidden by targeted PGD, eps 2/255 |
|---|---|---|---|---|---|---|
| siamese | 0.361 | 0.081 | 0.130 | 0.015 | 0.000 | 100.0% |
| siamese_ctx | 0.358 | 0.088 | 0.131 | 0.013 | 0.000 | 100.0% |
