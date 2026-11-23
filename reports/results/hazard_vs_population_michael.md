| model | seeds | val macro-F1 | test macro-F1 | damage-F1 | accuracy | ordinal MAE | F1 no / minor / major / destroyed | ensemble macro-F1 | ECE (ens.) |
|---|---|---|---|---|---|---|---|---|---|
| population | 3 | 0.780 ± 0.029 | 0.370 ± 0.009 | 0.244 ± 0.021 | 0.602 ± 0.018 | 0.536 ± 0.012 | 0.755 / 0.265 / 0.126 / 0.334 | 0.374 | 0.165 |
| hazard | 3 | 0.785 ± 0.025 | 0.393 ± 0.021 | 0.303 ± 0.027 | 0.589 ± 0.016 | 0.547 ± 0.034 | 0.743 / 0.302 / 0.181 / 0.345 | 0.394 | 0.177 |

| difference (ensembles) | macro-F1 [95% CI] | damage-F1 [95% CI] | accuracy [95% CI] | per-seed macro-F1 diffs |
|---|---|---|---|---|
| hazard - population | +0.020 [+0.008, +0.031] | +0.048 [+0.025, +0.072] | -0.017 [-0.026, -0.009] | +0.009, +0.039, +0.021 |
