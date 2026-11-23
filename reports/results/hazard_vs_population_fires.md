| model | seeds | val macro-F1 | test macro-F1 | damage-F1 | accuracy | ordinal MAE | F1 no / minor / major / destroyed | ensemble macro-F1 | ECE (ens.) |
|---|---|---|---|---|---|---|---|---|---|
| population | 3 | 0.719 ± 0.034 | 0.384 ± 0.020 | 0.037 ± 0.007 | 0.649 ± 0.056 | 0.566 ± 0.058 | 0.788 / 0.018 / 0.022 / 0.710 | 0.401 | 0.030 |
| hazard | 3 | 0.727 ± 0.021 | 0.417 ± 0.006 | 0.055 ± 0.006 | 0.768 ± 0.021 | 0.392 ± 0.022 | 0.886 / 0.026 / 0.033 / 0.723 | 0.430 | 0.094 |

| difference (ensembles) | macro-F1 [95% CI] | damage-F1 [95% CI] | accuracy [95% CI] | per-seed macro-F1 diffs |
|---|---|---|---|---|
| hazard - population | +0.029 [+0.022, +0.035] | +0.020 [+0.004, +0.034] | +0.104 [+0.088, +0.118] | +0.040, +0.042, +0.015 |
