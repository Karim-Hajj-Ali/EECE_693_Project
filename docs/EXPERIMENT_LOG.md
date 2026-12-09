# Experiment log

Record every real run here: run ID, command, held-out disasters, and the numbers from `results.json`.
Leave a row empty until it has been run. Run IDs (R01, R02, ...) follow the order in which the runs
were started; an entry can contain several related jobs, all listed in it. Numbers are copied from the run's `results.json` (4 decimals).

Data for all runs below: crops from `D:\xbd_work\crops` built with `--size 64 --max-per-disaster 10000`
(seed 0), i.e. **85,273 buildings** from 10 disasters. Validation = 10% of the *tiles* of the training
disasters (seed 0). Macro-F1 / damage-F1 average only over classes present in the test set
(see `docs/TECHNICAL_NOTES.md`); in all runs below all 4 classes are present.

## Summary (test = held-out disaster(s))

| run | model | test disasters | macro-F1 | damage-F1 | acc | notes |
|------|-------|----------------|----------|-----------|-----|-------|
| R01 | majority_class | hurricane-michael | 0.1975 | 0.0000 | 0.6527 | always predicts no-damage |
| R01 | logreg_features | hurricane-michael | 0.2639 | 0.1610 | 0.3816 | class_weight=balanced |
| R01 | gbdt_features | hurricane-michael | 0.2770 | 0.1651 | 0.4319 | class_weight=balanced |
| R02 | majority_class | santa-rosa-wildfire + socal-fire | 0.2204 | 0.0000 | 0.7881 | |
| R02 | logreg_features | santa-rosa-wildfire + socal-fire | 0.3372 | 0.0262 | 0.5883 | |
| R02 | gbdt_features | santa-rosa-wildfire + socal-fire | 0.3558 | 0.0334 | 0.6910 | |
| R04 | post_only | hurricane-michael | 0.3704 | 0.2457 | 0.5881 | ResNet-18 pretrained, 10 ep, up128 |
| R05 | early | hurricane-michael | 0.3520 | 0.2450 | 0.5814 | ResNet-18 pretrained, 6-ch, 10 ep, up128 |
| R05 | siamese | hurricane-michael | 0.3554 | 0.2309 | 0.5993 | ResNet-18 pretrained, shared enc, 10 ep, up128 |
| R06 | post_only | santa-rosa-wildfire + socal-fire | 0.3626 | 0.0484 | 0.6177 | same settings as michael runs |
| R06 | siamese | santa-rosa-wildfire + socal-fire | 0.4027 | 0.0469 | 0.7056 | same settings as michael runs |
| R11 | post_only | hurricane-michael | 0.362 ± 0.017 | 0.231 ± 0.056 | 0.594 ± 0.021 | 3 seeds, mean ± sd (stage 2) |
| R11 | early | hurricane-michael | 0.373 ± 0.015 | 0.256 ± 0.037 | 0.595 ± 0.022 | 3 seeds |
| R11 | siamese | hurricane-michael | 0.359 ± 0.011 | 0.219 ± 0.053 | 0.610 ± 0.004 | 3 seeds |
| R11 | post_only | santa-rosa-wildfire + socal-fire | 0.359 ± 0.023 | 0.042 ± 0.004 | 0.613 ± 0.041 | 3 seeds |
| R11 | early | santa-rosa-wildfire + socal-fire | 0.371 ± 0.019 | 0.038 ± 0.008 | 0.713 ± 0.041 | 3 seeds |
| R11 | siamese | santa-rosa-wildfire + socal-fire | 0.407 ± 0.006 | 0.048 ± 0.004 | 0.716 ± 0.017 | 3 seeds |
| R13 | siamese + GHSL | hurricane-michael | 0.370 ± 0.009 | 0.244 ± 0.021 | 0.602 ± 0.018 | 3 seeds, late fusion |
| R13 | siamese + GHSL | santa-rosa-wildfire + socal-fire | 0.384 ± 0.020 | 0.037 ± 0.007 | 0.649 ± 0.056 | 3 seeds, late fusion |

## R01 — classical baselines, hurricane-michael held out

```powershell
$env:PYTHONPATH = "src"
python -m xbd_damage.baseline --shards D:\xbd_work\crops --test-disasters hurricane-michael --out D:\xbd_work\runs\baseline_michael
```

Split sizes: train 68,305 / val 6,968 / test 10,000. Wall time 124 s on CPU (16 threads), all three models.
Copy of results: `reports/results/baseline_michael.json`.

Test support: no-damage 6,527 · minor 2,288 · major 854 · destroyed 331.

| model | split | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no-dmg | F1 minor | F1 major | F1 destroyed |
|-------|-------|----------|-----------|-----|-------------|-----------|----------|----------|--------------|
| majority_class | val  | 0.2158 | 0.0000 | 0.7595 | 0.5017 | 0.8633 | 0.0000 | 0.0000 | 0.0000 |
| majority_class | test | 0.1975 | 0.0000 | 0.6527 | 0.4989 | 0.7899 | 0.0000 | 0.0000 | 0.0000 |
| logreg_features | val  | 0.5072 | 0.4635 | 0.6480 | 0.6692 | 0.7675 | 0.3296 | 0.4664 | 0.4652 |
| logreg_features | test | 0.2639 | 0.1610 | 0.3816 | 0.9709 | 0.5380 | 0.2882 | 0.0773 | 0.1520 |
| gbdt_features | val  | 0.5920 | 0.5522 | 0.7491 | 0.4742 | 0.8521 | 0.4063 | 0.5713 | 0.5382 |
| gbdt_features | test | 0.2770 | 0.1651 | 0.4319 | 0.9122 | 0.6224 | 0.2534 | 0.0838 | 0.1484 |

Test confusion matrices (rows = true, cols = predicted; order no / minor / major / destroyed):

- logreg: `[[2804,1975,870,878],[748,775,357,408],[288,250,85,231],[56,91,32,152]]`
- gbdt:   `[[3508,1351,868,800],[891,566,340,491],[288,187,92,287],[59,76,43,153]]`

## R02 — classical baselines, both fires held out

```powershell
python -m xbd_damage.baseline --shards D:\xbd_work\crops --test-disasters santa-rosa-wildfire socal-fire --out D:\xbd_work\runs\baseline_fires
```

Split sizes: train 59,161 / val 6,112 / test 20,000. Wall time 129 s on CPU.
Copy of results: `reports/results/baseline_fires.json`.

Test support: no-damage 15,761 · minor 147 · major 95 · destroyed 3,997.

| model | split | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no-dmg | F1 minor | F1 major | F1 destroyed |
|-------|-------|----------|-----------|-----|-------------|-----------|----------|----------|--------------|
| majority_class | val  | 0.2112 | 0.0000 | 0.7315 | 0.4640 | 0.8449 | 0.0000 | 0.0000 | 0.0000 |
| majority_class | test | 0.2204 | 0.0000 | 0.7881 | 0.6164 | 0.8815 | 0.0000 | 0.0000 | 0.0000 |
| logreg_features | val  | 0.4396 | 0.3684 | 0.5872 | 0.7520 | 0.7252 | 0.3589 | 0.4509 | 0.2235 |
| logreg_features | test | 0.3372 | 0.0262 | 0.5883 | 0.7504 | 0.7356 | 0.0108 | 0.0174 | 0.5850 |
| gbdt_features | val  | 0.5370 | 0.4873 | 0.6944 | 0.4974 | 0.8100 | 0.4224 | 0.5618 | 0.3538 |
| gbdt_features | test | 0.3558 | 0.0334 | 0.6910 | 0.5485 | 0.8398 | 0.0145 | 0.0210 | 0.5479 |

Per test disaster (macro-F1 / acc; F1 destroyed):

| model | santa-rosa-wildfire | socal-fire |
|-------|---------------------|------------|
| logreg_features | 0.3608 / 0.6098; 0.6961 | 0.2771 / 0.5667; 0.3281 |
| gbdt_features   | 0.3861 / 0.7062; 0.6661 | 0.2811 / 0.6758; 0.2492 |

Test confusion matrices:

- logreg: `[[9482,2671,2280,1328],[58,20,15,54],[14,22,25,34],[466,837,456,2238]]`
- gbdt:   `[[12010,1983,1120,648],[71,22,30,24],[27,31,20,17],[734,855,640,1768]]`
## R03 — 1-epoch timing runs (michael split, not final results)

Purpose: measure time per epoch to choose the number of epochs. GPU: RTX 3050 Ti Laptop (4 GB), AMP.

```powershell
python -m xbd_damage.train --shards D:\xbd_work\crops --model <post_only|early|siamese> --test-disasters hurricane-michael `
    --epochs 1 --upsample 128 --batch-size 64 --workers 0 --seed 0 --out D:\xbd_work\runs\timing\<model>_up128
```

| model | train s/epoch | val macro-F1 | test macro-F1 | test damage-F1 | test acc | process wall time |
|-------|---------------|--------------|---------------|----------------|----------|-------------------|
| post_only | 84.4 | 0.7438 | 0.316 | 0.198 | 0.587 | 130 s |
| early | 89.2 | 0.7195 | 0.350 | 0.236 | 0.533 | 133 s |
| siamese | 129.6 | 0.7112 | 0.346 | 0.135 | 0.566 | 181 s |

(Test values here are as printed with 3 decimals after a single epoch; use only as a sanity check.)

## R04 — post_only (ResNet-18), hurricane-michael held out

```powershell
python -m xbd_damage.train --shards D:\xbd_work\crops --model post_only --test-disasters hurricane-michael `
    --epochs 10 --upsample 128 --batch-size 64 --workers 0 --seed 0 --out D:\xbd_work\runs\post_only_michael
python -m xbd_damage.evaluate --run D:\xbd_work\runs\post_only_michael --shards D:\xbd_work\crops --out D:\xbd_work\runs\post_only_michael\analysis
```

RTX 3050 Ti, AMP, class weights `sqrt`. Training time 849.6 s (10 epochs), whole process 941 s.
Best validation macro-F1 0.7996 at epoch 10 (that checkpoint is tested). Latency 4.72 ms/building (batch 1).
Copies: `reports/results/post_only_michael.json`, `reports/results/post_only_michael_analysis.json`;
figures `reports/figures/post_only_michael_{confusion_matrix,f1_by_area,error_gallery}.png`.

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|----|
| train loss | 0.6557 | 0.5322 | 0.4933 | 0.4676 | 0.4352 | 0.4011 | 0.3718 | 0.3388 | 0.3106 | 0.2916 |
| val macro-F1 | 0.7338 | 0.7792 | 0.7438 | 0.7609 | 0.7421 | 0.7752 | 0.7797 | 0.7968 | 0.7952 | 0.7996 |

| split | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no-dmg | F1 minor | F1 major | F1 destroyed |
|-------|----------|-----------|-----|-------------|-----------|----------|----------|--------------|
| val  | 0.7996 | 0.7831 | 0.9054 | 0.1607 | 0.9537 | 0.6357 | 0.7968 | 0.8121 |
| test | 0.3704 | 0.2457 | 0.5881 | 0.5309 | 0.7397 | 0.3044 | 0.1173 | 0.3201 |

Test precision / recall: no-damage 0.7152 / 0.7659 · minor 0.3011 / 0.3077 · major 0.2143 / 0.0808 · destroyed 0.3114 / 0.3293.

Test confusion matrix: `[[4999,1254,119,155],[1451,704,81,52],[462,289,69,34],[78,91,53,109]]`

Error analysis: 4,119 errors, 76.8% of them off by one damage level. By building-area quartile
(edges 20 / 473 / 918 / 1380 / 98,257 px²): macro-F1 0.3577 / 0.3525 / 0.3649 / 0.3596,
accuracy 0.5386 / 0.5562 / 0.6396 / 0.6180.

## R05 — early and siamese (ResNet-18), hurricane-michael held out

Same settings as post_only (seed 0, 10 epochs, batch 64, `--upsample 128`, workers 0, class weights `sqrt`):

```powershell
foreach ($m in "early", "siamese") {
  python -m xbd_damage.train --shards D:\xbd_work\crops --model $m --test-disasters hurricane-michael `
      --epochs 10 --upsample 128 --batch-size 64 --workers 0 --seed 0 --out D:\xbd_work\runs\${m}_michael
  python -m xbd_damage.evaluate --run D:\xbd_work\runs\${m}_michael --shards D:\xbd_work\crops --out D:\xbd_work\runs\${m}_michael\analysis
}
```

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|----|
| early val macro-F1 | 0.6729 | 0.7446 | 0.7727 | 0.7417 | 0.7697 | 0.7844 | 0.7844 | **0.7998** | 0.7847 | 0.7867 |
| siamese val macro-F1 | 0.7300 | 0.7541 | 0.7822 | 0.7911 | 0.7950 | 0.7926 | 0.7798 | **0.7994** | 0.7975 | 0.7993 |
| siamese epoch seconds | 136.0 | 135.8 | 133.9 | 133.4 | 159.3 | 180.1 | 178.8 | 260.4 | 516.2 | 516.2 |

Best epoch (tested checkpoint): 8 for both. Training time: early 845.4 s, siamese 2208.4 s. **The siamese
time is inflated**: epochs 1-4 took ~134 s as in the timing run, then the machine slowed down (epochs
9-10 took 516 s), and its batch-1 latency here (9.12 ms) is also above its timing run (6.61 ms).
Use the timing-run numbers for efficiency until re-measured. early latency 4.70 ms.

| model | split | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no-dmg | F1 minor | F1 major | F1 destroyed |
|-------|-------|----------|-----------|-----|-------------|-----------|----------|----------|--------------|
| early | val  | 0.7998 | 0.7861 | 0.9043 | 0.1688 | 0.9536 | 0.6586 | 0.7776 | 0.8094 |
| early | test | 0.3520 | 0.2450 | 0.5814 | 0.5369 | 0.7359 | 0.3173 | 0.1395 | 0.2152 |
| siamese | val  | 0.7994 | 0.7816 | 0.9103 | 0.1462 | 0.9604 | 0.6315 | 0.7827 | 0.8231 |
| siamese | test | 0.3554 | 0.2309 | 0.5993 | 0.5733 | 0.7570 | 0.2250 | 0.1184 | 0.3212 |

Test recall (no / minor / major / destroyed): early 0.7503 / 0.3326 / 0.1030 / 0.2054;
siamese 0.8171 / 0.1783 / 0.0785 / 0.5589.

Test confusion matrices:

- early:   `[[4897,1363,148,119],[1353,761,102,72],[458,266,88,42],[74,119,70,68]]`
- siamese: `[[5333,745,84,365],[1608,408,89,183],[545,154,67,88],[76,32,38,185]]`

Errors / off-by-one share: early 4,186 / 76.3%; siamese 4,007 / 67.9%.
Macro-F1 by area quartile: early 0.3401 / 0.3490 / 0.3443 / 0.3361; siamese 0.3548 / 0.3263 / 0.3609 / 0.3501.

### Comparison and paired bootstrap

```powershell
python -m xbd_damage.compare --baseline D:\xbd_work\runs\baseline_michael\results.json `
    --runs post_only=D:\xbd_work\runs\post_only_michael early=D:\xbd_work\runs\early_michael siamese=D:\xbd_work\runs\siamese_michael `
    --pairs post_only:early post_only:siamese early:siamese --n-boot 1000 --out reports\results\comparison_michael
```

Bootstrap: 1,000 resamples of the 331 michael test tiles (whole tiles resampled), both models scored on
the same resample. Difference = second model − first; 95% percentile interval.

| difference | macro-F1 | damage-F1 | accuracy |
|------------|----------|-----------|----------|
| early − post_only | −0.0184 [−0.0351, −0.0012] | −0.0007 [−0.0357, +0.0379] | −0.0067 [−0.0187, +0.0059] |
| siamese − post_only | −0.0150 [−0.0321, +0.0030] | −0.0148 [−0.0509, +0.0229] | +0.0112 [−0.0011, +0.0225] |
| siamese − early | +0.0034 [−0.0164, +0.0239] | −0.0141 [−0.0493, +0.0196] | +0.0179 [+0.0057, +0.0299] |

Files: `reports/results/comparison_michael.{csv,md}`, `reports/results/comparison_michael_bootstrap.json`.

## R06 — post_only and siamese, both fires held out

```powershell
foreach ($m in "post_only", "siamese") {
  python -m xbd_damage.train --shards D:\xbd_work\crops --model $m --test-disasters santa-rosa-wildfire socal-fire `
      --epochs 10 --upsample 128 --batch-size 64 --workers 0 --seed 0 --out D:\xbd_work\runs\${m}_fires
  python -m xbd_damage.evaluate --run D:\xbd_work\runs\${m}_fires --shards D:\xbd_work\crops --out D:\xbd_work\runs\${m}_fires\analysis
}
python -m xbd_damage.compare --baseline D:\xbd_work\runs\baseline_fires\results.json `
    --runs post_only=D:\xbd_work\runs\post_only_fires siamese=D:\xbd_work\runs\siamese_fires `
    --pairs post_only:siamese --n-boot 1000 --out reports\results\comparison_fires
```

Split: train 59,161 / val 6,112 / test 20,000. Train class counts 40,599 / 8,120 / 6,702 / 3,740, loss
weights 0.44 / 0.99 / 1.09 / 1.47. Training time: post_only 879.8 s, siamese 1121.4 s (other jobs
shared the machine during post_only epochs 3-7, so these times are not clean measurements).

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|----|
| post_only val macro-F1 | 0.6345 | 0.6226 | 0.6886 | 0.7029 | 0.7096 | 0.7146 | 0.7221 | 0.7277 | **0.7300** | 0.7297 |
| siamese val macro-F1 | 0.6445 | 0.6821 | 0.7150 | 0.7265 | 0.7065 | 0.7171 | 0.7199 | 0.7000 | 0.7313 | **0.7339** |

| model | split | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no-dmg | F1 minor | F1 major | F1 destroyed |
|-------|-------|----------|-----------|-----|-------------|-----------|----------|----------|--------------|
| post_only | val  | 0.7300 | 0.7102 | 0.8559 | 0.2070 | 0.9282 | 0.6070 | 0.7482 | 0.6366 |
| post_only | test | 0.3626 | 0.0484 | 0.6177 | 0.6153 | 0.7791 | 0.0280 | 0.0227 | 0.6208 |
| siamese | val  | 0.7339 | 0.7132 | 0.8599 | 0.1967 | 0.9315 | 0.5912 | 0.7521 | 0.6606 |
| siamese | test | 0.4027 | 0.0469 | 0.7056 | 0.4902 | 0.8327 | 0.0242 | 0.0241 | 0.7298 |

Test recall (no / minor / major / destroyed): post_only 0.6568 / 0.2721 / 0.5263 / 0.4781;
siamese 0.7259 / 0.1837 / 0.4000 / 0.6517.

Test confusion matrices:

- post_only: `[[10352,2234,2956,219],[38,40,52,17],[14,18,50,13],[409,416,1261,1911]]`
- siamese:   `[[11441,1689,2134,497],[58,27,49,13],[9,21,38,27],[210,345,837,2605]]`

Per test disaster (macro-F1 / acc; F1 destroyed): post_only santa-rosa 0.3864 / 0.6405; 0.7409,
socal 0.2887 / 0.5948; 0.3044. siamese santa-rosa 0.4175 / 0.7151; 0.8412, socal 0.3370 / 0.6960; 0.4249.

Comparison table (`reports/results/comparison_fires.md`):

| model | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no / minor / major / destroyed |
|-------|----------|-----------|-----|-------------|-----------------------------------|
| majority_class | 0.2204 | 0.0000 | 0.7881 | 0.6164 | 0.8815 / 0 / 0 / 0 |
| logreg_features | 0.3372 | 0.0262 | 0.5883 | 0.7504 | 0.7356 / 0.0108 / 0.0174 / 0.5850 |
| gbdt_features | 0.3558 | 0.0334 | 0.6910 | 0.5485 | 0.8398 / 0.0145 / 0.0210 / 0.5479 |
| post_only | 0.3626 | 0.0484 | 0.6177 | 0.6153 | 0.7791 / 0.0280 / 0.0227 / 0.6208 |
| siamese | 0.4027 | 0.0469 | 0.7056 | 0.4902 | 0.8327 / 0.0242 / 0.0241 / 0.7298 |

Paired bootstrap, 1,000 resamples of the 596 test tiles, siamese − post_only: macro-F1 **+0.0401
[+0.0278, +0.0510]**, damage-F1 −0.0015 [−0.0127, +0.0084], accuracy +0.0879 [+0.0673, +0.1083].

## R07 — checkpoint 4 analyses (no retraining)

**Re-run of evaluate.py** on the three michael runs after adding per-quartile class counts / per-class
F1 and the list of most confident errors to `analysis.json` (overall metrics unchanged).

**Pre-image ablation** (`xbd_damage.pre_ablation`): test set scored with the pre crop unchanged, replaced
by a black image ("zeros", all pixels 0 before normalisation), or by the pre crop of a random other test
building ("shuffled", fixed derangement, seed 0). "changed" = share of buildings whose predicted
class differs from the unablated prediction. post_only is a sanity check (it ignores pre: no change).

```powershell
python -m xbd_damage.pre_ablation --run D:\xbd_work\runs\<run> --shards D:\xbd_work\crops
```

| run | mode | macro-F1 | damage-F1 | acc | changed | F1 no / minor / major / destroyed |
|-----|------|----------|-----------|-----|---------|-----------------------------------|
| post_only_michael | original / zeros / shuffled | 0.3704 | 0.2457 | 0.5881 | 0 | 0.7397 / 0.3044 / 0.1173 / 0.3201 |
| early_michael | original | 0.3520 | 0.2450 | 0.5814 | — | 0.7359 / 0.3173 / 0.1395 / 0.2152 |
| early_michael | zeros | 0.2620 | 0.0549 | 0.6502 | 0.3487 | 0.7887 / 0.1941 / 0.0414 / 0.0237 |
| early_michael | shuffled | 0.3248 | 0.2371 | 0.5044 | 0.3640 | 0.6664 / 0.3003 / 0.1613 / 0.1713 |
| siamese_michael | original | 0.3554 | 0.2309 | 0.5993 | — | 0.7570 / 0.2250 / 0.1184 / 0.3212 |
| siamese_michael | zeros | 0.3242 | 0.1994 | 0.5781 | 0.2061 | 0.7529 / 0.1686 / 0.1109 / 0.2645 |
| siamese_michael | shuffled | 0.3417 | 0.2327 | 0.5653 | 0.2705 | 0.7311 / 0.2359 / 0.1262 / 0.2734 |
| post_only_fires | original / zeros / shuffled | 0.3626 | 0.0484 | 0.6177 | 0 | 0.7791 / 0.0280 / 0.0227 / 0.6208 |
| siamese_fires | original | 0.4027 | 0.0469 | 0.7056 | — | 0.8327 / 0.0242 / 0.0241 / 0.7298 |
| siamese_fires | zeros | 0.3785 | 0.0442 | 0.6111 | 0.3121 | 0.7613 / 0.0248 / 0.0211 / 0.7068 |
| siamese_fires | shuffled | 0.3505 | 0.0347 | 0.5333 | 0.4011 | 0.6686 / 0.0189 / 0.0168 / 0.6976 |

Predicted-class counts (no / minor / major / destroyed), michael early: original 6782 / 2509 / 408 / 301,
zeros 9147 / 783 / 63 / 7, shuffled 5597 / 2966 / 1056 / 381; siamese_fires: original
11718 / 2082 / 3058 / 3142, zeros 10256 / 1061 / 6356 / 2327, shuffled 8339 / 3137 / 5256 / 3268.
Copies: `reports/results/pre_ablation_<run>.json`.

**Major-damage / flood analysis** (`xbd_damage.major_analysis`, michael runs; "flood" = the three
disasters xBD labels `flooding`: hurricane-harvey, hurricane-florence, midwest-flooding):

```powershell
python -m xbd_damage.major_analysis --run D:\xbd_work\runs\<post_only|siamese>_michael --shards D:\xbd_work\crops --out D:\xbd_work\runs\<model>_michael\major
```

Training-split counts (no / minor / major / destroyed) and share of all training major-damage:

| training disaster | counts | share of major |
|-------------------|--------|----------------|
| hurricane-harvey | 4478 / 1152 / 3237 / 168 | 0.5381 |
| hurricane-matthew | 1903 / 4655 / 1405 / 1545 | 0.2335 |
| hurricane-florence | 4267 / 112 / 1006 / 52 | 0.1672 |
| palu-tsunami | 7327 / 0 / 172 / 1588 | 0.0286 |
| midwest-flooding | 7247 / 129 / 98 / 66 | 0.0163 |
| socal-fire | 7522 / 75 / 47 / 1112 | 0.0078 |
| santa-rosa-wildfire | 6653 / 58 / 38 / 2500 | 0.0063 |
| guatemala-volcano | 639 / 9 / 9 / 25 | 0.0015 |
| mexico-earthquake | 8976 / 30 / 4 / 1 | 0.0007 |

Flood disasters: **72.16% of training major-damage**, 32.23% of all training buildings.

Validation major-damage (precision / recall / F1, support) per training disaster:

| disaster | support | post_only | siamese |
|----------|---------|-----------|---------|
| hurricane-florence | 239 | 0.9612 / 0.9331 / 0.9469 | 0.9532 / 0.9372 / 0.9451 |
| hurricane-harvey | 386 | 0.7155 / 0.8860 / 0.7917 | 0.7082 / 0.8549 / 0.7746 |
| hurricane-matthew | 56 | 0.5000 / 0.3393 / 0.4043 | 0.3667 / 0.1964 / 0.2558 |
| midwest-flooding | 21 | 0.7619 / 0.7619 / 0.7619 | 0.8000 / 0.5714 / 0.6667 |
| others | ≤ 8 each | — | — |

Michael true major-damage (854) predicted as no / minor / major / destroyed: post_only 462 / 289 / 69 / 34;
siamese 545 / 154 / 67 / 88. Wrong major predictions (true no / minor / destroyed): post_only 119 / 81 / 53,
siamese 84 / 89 / 38.

Nearest training neighbours (k = 10, cosine, penultimate features of the same model). Share of
neighbours that are flood-disaster buildings / flood major-damage / other major-damage, and the most
common neighbour disaster:

| query group (michael) | n | post_only: flood / flood-major / other-major | siamese: flood / flood-major / other-major |
|-----------------------|---|----------------------------------------------|--------------------------------------------|
| true major, predicted major | 69 / 67 | 0.281 / 0.148 / 0.351 | 0.190 / 0.084 / 0.376 |
| true major, missed | 785 / 787 | 0.265 / 0.013 / 0.038 | 0.323 / 0.006 / 0.020 |
| predicted major, wrong | 253 / 211 | **0.530 / 0.388** / 0.202 | 0.273 / 0.137 / 0.380 |
| true no-damage (reference) | 6527 | 0.418 / 0.015 / 0.012 | 0.303 / 0.004 / 0.011 |
| true minor (reference) | 2288 | 0.338 / 0.018 / 0.029 | 0.335 / 0.010 / 0.026 |
| true destroyed (reference) | 331 | 0.186 / 0.029 / 0.100 | 0.126 / 0.017 / 0.101 |

post_only, wrongly predicted major: neighbours from harvey 32.5%, matthew 22.2%, florence 16.8%.
post_only, missed major: neighbour labels no-damage 65.4%, minor 26.6%, major 5.1%; neighbour disasters
matthew 36.7%, palu 18.2%, harvey 10.2%. Copies: `reports/results/major_analysis_<model>_michael.json`,
figure `reports/figures/major_gallery_<model>_michael.png`.

## R08 — pre-event OpenStreetMap coverage (for the multimodal plan)

```powershell
python -m xbd_damage.osm_coverage --index D:\xbd_work\index.csv --geotransforms D:\xbd_geo\xview_geotransforms.json --out reports\results\osm_coverage
```

ohsome API v1.10.4; OSM building polygons in all 2,241 xBD tiles that have labelled buildings, the
day before each event start (xBD Table 1), +60 days and +365 days. Pre-event OSM / xBD buildings:
guatemala 0.94, florence 0.002, harvey 0.019, matthew 0.23, michael 0.019, mexico 0.023, midwest 0.017,
palu 0.81, santa-rosa 0.010, socal 0.87; all tiles 39,495 / 159,794 = 0.25. Growth by +60 days:
michael ×43.9, harvey ×15.3, santa-rosa ×7.6, matthew ×4.6, mexico ×3.0. Full table in
`docs/MULTIMODAL_PLAN.md` Section 5 and `reports/results/osm_coverage.csv`.

## R09 — Grad-CAM, post_only vs siamese (checkpoint 5)

```powershell
foreach ($s in "michael", "fires") {
  python -m xbd_damage.gradcam --runs D:\xbd_work\runs\post_only_$s D:\xbd_work\runs\siamese_$s --shards D:\xbd_work\crops --out D:\xbd_work\runs\gradcam_$s
}
```

Grad-CAM on ResNet-18 `layer4` (4x4 feature map at 128 px input, upsampled to the 64 px crop),
target = predicted class, each map scaled to its own maximum. The script checks that its predictions
equal the stored test predictions. Figures: 16 buildings per setting (per true class, one random
building from each group: both right, both wrong, only post_only right, only siamese right, seed 0):
`reports/figures/gradcam_<setting>_{agree,disagree}.png`.

Statistics on 1,000 random test buildings (seed 0): share of saliency inside the central square of
side S/1.5 (where the building is, given the 1.5x context crop; uniform map = 0.444), and share of maps
that are empty (no positive evidence for the predicted class). Copies: `reports/results/gradcam_stats_<setting>.json`.

| setting | model: branch | empty maps | centre share all | correct | wrong | by true class no / minor / major / destroyed |
|---------|---------------|------------|------------------|---------|-------|-----------------------------------------------|
| michael | post_only: post | 0.000 | 0.4808 | 0.4880 | 0.4709 | 0.4829 / 0.4756 / 0.4791 / 0.4784 |
| michael | siamese: pre | 0.053 | 0.3827 | 0.3756 | 0.3936 | 0.3798 / 0.3790 / 0.3920 / 0.4534 |
| michael | siamese: post | 0.016 | 0.3892 | 0.3724 | 0.4141 | 0.3872 / 0.3812 / 0.3917 / 0.4925 |
| fires | post_only: post | 0.000 | 0.4709 | 0.4714 | 0.4702 | 0.4624 / 0.4775 / 0.5076 / 0.5056 |
| fires | siamese: pre | 0.079 | 0.4106 | 0.4116 | 0.4080 | 0.4114 / 0.3941 / 0.4953 / 0.4049 |
| fires | siamese: post | 0.005 | 0.4024 | 0.3858 | 0.4446 | 0.3810 / 0.4626 / 0.5119 / 0.4867 |

## R10 — efficiency benchmark (checkpoint 6)

```powershell
python -m xbd_damage.efficiency --shards D:\xbd_work\crops --test-disasters hurricane-michael `
    --runs post_only=D:\xbd_work\runs\post_only_michael early=D:\xbd_work\runs\early_michael siamese=D:\xbd_work\runs\siamese_michael `
    --out D:\xbd_work\runs\efficiency_michael
# run 2: same command with the model order reversed (siamese, early, post_only), --out ...\efficiency_michael_rev
```

Machine: RTX 3050 Ti Laptop GPU (4 GB), AMD Ryzen 7 5800H, torch 2.15.0+cu134, **on mains power**
(Windows BatteryStatus = 2 before and after both runs), no other GPU jobs. Training: one full epoch
(1,068 steps, batch 64, AMP, AdamW, workers 0, 128 px) from ImageNet weights on the michael training
split (68,305 buildings). Inference: trained michael checkpoints, fp32, batch-1 latency = median of
200 runs (GPU) / 50 runs (CPU, 8 threads); batch-64 time = median of 50 runs on a fixed batch;
test set = all 10,000 michael buildings incl. data loading. Peak GPU memory = PyTorch
`max_memory_allocated` (excludes the CUDA context). Copies: `reports/results/efficiency_run1.json`,
`efficiency_run2_reversed.json`.

| model | run | train s/epoch | peak GPU MB train (alloc / reserved) | batch-64 ms (median / p90) | GPU batch-1 ms (median / p90) | CPU batch-1 ms (median / p90) | test set s | peak GPU MB infer |
|-------|-----|---------------|--------------------------------------|----------------------------|-------------------------------|-------------------------------|------------|-------------------|
| post_only | 1 | 85.8 | 417 / 474 | 23.07 / 25.38 | 7.26 / 8.08 | 13.1 / 14.4 | 9.5 | 195 |
| post_only | 2 | 87.0 | 425 / 512 | 24.91 / 25.14 | 4.87 / 7.05 | 12.6 / 13.8 | 7.1 | 195 |
| early | 1 | 89.2 | 442 / 518 | 25.21 / 26.98 | 4.50 / 4.68 | 12.1 / 13.8 | 9.2 | 207 |
| early | 2 | 87.4 | 442 / 518 | 26.63 / 27.13 | 5.05 / 9.95 | 13.7 / 14.9 | 7.4 | 207 |
| siamese | 1 | 131.3 | 681 / 862 | 44.61 / 47.72 | 4.89 / 7.82 | 18.1 / 18.8 | 12.9 | 336 |
| siamese | 2 | 129.9 | 677 / 856 | 45.15 / 47.70 | 5.54 / 8.03 | 18.3 / 18.9 | 10.5 | 337 |

Params: post_only 11.18 M, early 11.19 M, siamese 11.57 M. Checkpoints: 42.7 / 42.7 / 44.2 MB.
post_only's 7.26 ms GPU latency in run 1 is a warm-up artifact (it was measured first; 4.87 ms when
measured last).

## Stage 2 runs (overnight 2026-11-10/11, Karim's laptop)

Machine for everything from here on: RTX 3060 Laptop GPU (6 GB), Intel i7-10750H, 15.8 GB RAM, on
mains power, usually **two trainings at the same time** (one per queue), so training minutes below are
not comparable with R10 or with each other. Crops were rebuilt locally into `data\crops` with the same
command and seed as before and came out identical (85,273 buildings, same split sizes and class counts).
All training runs use the R04 settings (ResNet-18 ImageNet, 10 epochs, `--upsample 128`, batch 64,
sqrt class weights, workers 0) unless the entry says otherwise. They were launched by
`scripts\run_queue.ps1 -Set <seeds|multimodal|extras|backbones>`, which writes `runs\<name>\stdout.log`
and one line per finished run in `runs\queue_<set>.log`. Example of the command the script runs:

```powershell
$env:PYTHONPATH = "src"
python -m xbd_damage.train --shards data\crops --model siamese --test-disasters hurricane-michael `
    --epochs 10 --upsample 128 --batch-size 64 --workers 0 --seed 1 --out runs\siamese_michael_s1
```

## R11: three seeds per model, both settings (queue `seeds`)

seed 0 of these is a rerun of R04 to R06 on this machine (post_only michael 0.3795 here vs 0.3704 in
R04, same code and seed, so GPU nondeterminism alone moves the score by ~0.01).

| run dir | seed | val macro-F1 | test macro-F1 | damage-F1 | acc | ordinal MAE | F1 no / minor / major / destroyed | train min |
|---|---|---|---|---|---|---|---|---|
| post_only_michael_s0 | 0 | 0.7945 | 0.3795 | 0.2732 | 0.5847 | 0.5395 | 0.736 / 0.297 / 0.143 / 0.341 | 12 |
| post_only_michael_s1 | 1 | 0.7352 | 0.3449 | 0.1674 | 0.5800 | 0.5838 | 0.737 / 0.229 / 0.065 / 0.348 | 36 |
| post_only_michael_s2 | 2 | 0.7573 | 0.3605 | 0.2517 | 0.6183 | 0.5339 | 0.774 / 0.167 / 0.183 / 0.318 | 24 |
| early_michael_s0 | 0 | 0.8036 | 0.3615 | 0.2205 | 0.6001 | 0.4996 | 0.755 / 0.307 / 0.099 / 0.285 | 23 |
| early_michael_s1 | 1 | 0.7439 | 0.3678 | 0.2541 | 0.5714 | 0.5424 | 0.722 / 0.322 / 0.126 / 0.301 | 32 |
| early_michael_s2 | 2 | 0.7843 | 0.3906 | 0.2937 | 0.6147 | 0.5138 | 0.769 / 0.252 / 0.179 / 0.363 | 25 |
| siamese_michael_s0 | 0 | 0.8034 | 0.3579 | 0.2375 | 0.6140 | 0.5507 | 0.770 / 0.212 / 0.130 / 0.320 | 39 |
| siamese_michael_s1 | 1 | 0.7393 | 0.3486 | 0.1595 | 0.6101 | 0.5212 | 0.768 / 0.252 / 0.060 / 0.313 | 42 |
| siamese_michael_s2 | 2 | 0.7931 | 0.3711 | 0.2601 | 0.6070 | 0.5314 | 0.760 / 0.237 / 0.144 / 0.343 | 42 |
| post_only_fires_s0 | 0 | 0.7277 | 0.3392 | 0.0431 | 0.6034 | 0.6864 | 0.771 / 0.026 / 0.020 / 0.540 | 34 |
| post_only_fires_s1 | 1 | 0.6812 | 0.3548 | 0.0381 | 0.5767 | 0.6528 | 0.734 / 0.017 / 0.024 / 0.645 | 33 |
| post_only_fires_s2 | 2 | 0.6973 | 0.3842 | 0.0449 | 0.6576 | 0.6000 | 0.798 / 0.027 / 0.020 / 0.692 | 20 |
| early_fires_s0 | 0 | 0.7287 | 0.3486 | 0.0371 | 0.6664 | 0.6044 | 0.821 / 0.015 / 0.027 / 0.532 | 18 |
| early_fires_s1 | 1 | 0.6753 | 0.3830 | 0.0471 | 0.7421 | 0.4723 | 0.865 / 0.020 / 0.032 / 0.615 | 21 |
| early_fires_s2 | 2 | 0.7209 | 0.3807 | 0.0304 | 0.7301 | 0.4963 | 0.861 / 0.012 / 0.023 / 0.627 | 21 |
| siamese_fires_s0 | 0 | 0.7344 | 0.4034 | 0.0487 | 0.7203 | 0.4562 | 0.849 / 0.024 / 0.027 / 0.714 | 15 |
| siamese_fires_s1 | 1 | 0.6905 | 0.4143 | 0.0439 | 0.7301 | 0.4626 | 0.845 / 0.020 / 0.027 / 0.766 | 30 |
| siamese_fires_s2 | 2 | 0.7328 | 0.4043 | 0.0509 | 0.6979 | 0.5162 | 0.824 / 0.026 / 0.027 / 0.740 | 31 |

Aggregated (mean ± sd, seed ensemble, paired tile bootstrap, calibration):

```powershell
python -m xbd_damage.aggregate --name michael --group post_only=runs/post_only_michael_s? early=runs/early_michael_s? `
    siamese=runs/siamese_michael_s? siamese_ctx=runs/siamese_ctx_michael_s? --baseline reports/results/baseline_michael.json `
    --pairs post_only:early post_only:siamese early:siamese siamese:siamese_ctx --out reports/results/seeds_michael --fig-dir reports/figures
# same with fires
```

Results in `reports/results/seeds_{michael,fires}.md` and TECHNICAL_NOTES Section 16.

## R12: robustness of the seed-0 checkpoints (no training)

```powershell
python -m xbd_damage.robustness run --runs "runs/*_michael_s0" "runs/*_fires_s0" --shards data\crops
python -m xbd_damage.robustness report --name michael --group post_only=runs/post_only_michael_s? early=runs/early_michael_s? `
    siamese=runs/siamese_michael_s? --shards data\crops --out reports/results/robustness_michael --fig-dir reports/figures
```

8 corruptions x 5 severities on the post image, colour matching, FGSM / PGD-10 / targeted PGD on
2,000 test buildings. Each run writes `runs\<run>\robustness.json`. Summary tables in
`reports/results/robustness_{michael,fires}.md` and TECHNICAL_NOTES Section 15. Only seed 0 was
scored; seeds 1 and 2 were not run through the robustness suite.

## R13: GHSL population context (multimodal runs A to D)

```powershell
python -m xbd_damage.ghsl features --raster data\ghsl\...\GHS_POP_GPW42015_GLOBE_R2015A_54009_250_v1_0.tif `
    --index data\index.csv --out data\context_ghsl.csv
python -m xbd_damage.ghsl report --context data\context_ghsl.csv --shards data\crops --out reports/results/ghsl_context   # EDA + run C
# run B: run_queue.ps1 -Set multimodal (adds --context data\context_ghsl.csv --context-dropout 0.3 --context-features log|rank)
python -m xbd_damage.fusion check --runs "runs/siamese_ctx*" --shards data\crops          # run D
```

| run dir | seed | val macro-F1 | test macro-F1 | damage-F1 | acc | ordinal MAE | F1 no / minor / major / destroyed | train min |
|---|---|---|---|---|---|---|---|---|
| siamese_ctx_michael_s0 | 0 | 0.8029 | 0.3608 | 0.2493 | 0.6158 | 0.5459 | 0.771 / 0.215 / 0.145 / 0.313 | 61 |
| siamese_ctx_michael_s1 | 1 | 0.7471 | 0.3711 | 0.2214 | 0.5818 | 0.5389 | 0.734 / 0.321 / 0.094 / 0.336 | 60 |
| siamese_ctx_michael_s2 | 2 | 0.7904 | 0.3777 | 0.2619 | 0.6087 | 0.5233 | 0.760 / 0.260 / 0.137 / 0.354 | 37 |
| siamese_ctx_fires_s0 | 0 | 0.7421 | 0.3792 | 0.0349 | 0.6510 | 0.5970 | 0.797 / 0.016 / 0.020 / 0.684 | 32 |
| siamese_ctx_fires_s1 | 1 | 0.6797 | 0.3674 | 0.0313 | 0.5924 | 0.6010 | 0.737 / 0.012 / 0.024 / 0.696 | 30 |
| siamese_ctx_fires_s2 | 2 | 0.7362 | 0.4066 | 0.0446 | 0.7046 | 0.4986 | 0.831 / 0.025 / 0.021 / 0.750 | 29 |
| siamese_ctxrank_fires_s0 | 0 | 0.7291 | 0.3951 | 0.0393 | 0.6643 | 0.5367 | 0.797 / 0.018 / 0.023 / 0.743 | 30 |
| siamese_ctxrank_michael_s0 | 0 | 0.7954 | 0.3971 | 0.2936 | 0.6095 | 0.5220 | 0.761 / 0.303 / 0.160 / 0.364 | 41 |
| siamese_ctx_michael_maskmatthew_s0 | 0 | 0.8060 | 0.3715 | 0.2362 | 0.6127 | 0.5322 | 0.762 / 0.260 / 0.112 / 0.352 | 36 |

Run D (context removed / shuffled at test time) is in each run's `context_check.json`. Discussion in
TECHNICAL_NOTES Section 17.

## R14: failure analysis on the seed ensembles (no training)

```powershell
python -m xbd_damage.failure_analysis --index data\index.csv --group post_only=runs/post_only_michael_s? `
    early=runs/early_michael_s? siamese=runs/siamese_michael_s? --name michael --out reports/results/failures_michael --fig-dir reports/figures
```

Output `reports/results/failures_{michael,fires}.md`, TECHNICAL_NOTES Section 18.

## R15: test-time batch-norm adaptation on the 18 seed models (no training)

```powershell
python -m xbd_damage.tta --runs "runs/post_only_michael_s?" "runs/early_michael_s?" "runs/siamese_michael_s?" `
    "runs/post_only_fires_s?" "runs/early_fires_s?" "runs/siamese_fires_s?" --shards data/crops
```

Then `xbd_damage.aggregate` with `runs/<model>_<setting>_s?` against `runs/adabn/<model>_<setting>_s?`.
Outputs `reports/results/adabn_{michael,fires}.md`. Only siamese on the fires improves
(+0.010 [+0.005, +0.016]), the other five cases get worse. TECHNICAL_NOTES Section 19.

## R16: terrain and hazard-footprint context layers (no training)

```powershell
python -m xbd_damage.hazard features   # data/context_hazard.csv
python -m xbd_damage.hazard report     # reports/results/hazard_context.{md,json}
```

Data in `data/ext/` (not committed): 17 SRTM tiles, IBTrACS v04r01 North Atlantic, NIFC perimeters for
the 2017 and 2018 California fires. Spearman rho of hazard distance with damage: -0.714 santa-rosa,
-0.481 socal, -0.265 michael, +0.353 florence. Feature-only GBDT: 0.151 michael, 0.219 fires.
TECHNICAL_NOTES Section 20. The fusion runs (`siamese_hz*`, queue `hazard`) were moved ahead of the
LODO sweep on 2026-11-14.

## R17: pretrained vs scratch (queue `seeds`)

`siamese_{michael,fires}_scratch_s0`, same settings plus `--no-pretrained`. Test macro-F1 0.297
(michael) and 0.380 (fires) against 0.358 and 0.403 pretrained, with nearly the same validation
scores. TECHNICAL_NOTES Section 21.

## R18: robustness suite on seeds 1 and 2 (no training)

`python -m xbd_damage.robustness run` on the 12 remaining seed checkpoints, then `robustness report`
with `runs/<model>_<setting>_s?` (same command as R12). `reports/results/robustness_{michael,fires}.md`
now hold 3-seed means. Early fusion turns out to be the most noise-robust model, not siamese.
TECHNICAL_NOTES Section 22.

## R19 to R22: queue `extras`

| run | what changes | test macro-F1 | val macro-F1 |
|---|---|---|---|
| siamese_michael_noise10_s0/1/2 | 10% of train/val labels moved one level | 0.314 / 0.387 / 0.367 | 0.697 / 0.650 / 0.684 |
| siamese_michael_noise20_s0/1/2 | 20% | 0.339 / 0.387 / 0.375 | 0.612 / 0.582 / 0.604 |
| siamese_michael_noise40_s0/1/2 | 40% | 0.331 / 0.354 / 0.368 | 0.482 / 0.470 / 0.482 |
| post_only_michael_nofloods_s0 | `--exclude-train` the 3 flood events | 0.378 | 0.741 |
| siamese_michael_nofloods_s0 | same | 0.370 | 0.737 |
| post_only_randomsplit_s0 | `--random-split 0.1` | 0.750 | 0.770 |
| siamese_randomsplit_s0 | same | 0.755 | 0.770 |
| siamese_michael_frac10_s0 | `--train-frac 0.1` | 0.344 | 0.744 |
| siamese_michael_frac25_s0 | `--train-frac 0.25` | 0.338 | 0.749 |
| siamese_michael_frac50_s0 | `--train-frac 0.5` | 0.362 | 0.789 |

Tables with bootstrap CIs: `reports/results/{label_noise_michael,nofloods_michael,learning_curve_michael}.md`
(`xbd_damage.aggregate`). TECHNICAL_NOTES Sections 23 to 26. Note: noise10_s2 and noise40_s2 show
400+ minutes in the queue log because the laptop was asleep during them, the real training time is
normal.

## R23: hazard and terrain context fusion (queue `hazard`, finished 2026-11-20)

`siamese_hz_{michael,fires}_s{0,1,2}`: siamese + `--context data/context_hazard.csv --context-features generic
--context-dropout 0.3`. `siamese_hztype_*` is the same with `--context-features generic_type` (adds the
hazard-type one-hots). About 30 to 35 min per run with two trainings sharing the GPU.

| run | test macro-F1 s0 / s1 / s2 | val macro-F1 s0 / s1 / s2 |
|---|---|---|
| siamese_hz_michael | 0.370 / 0.410 / 0.399 | 0.808 / 0.758 / 0.791 |
| siamese_hztype_michael | 0.396 / 0.357 / 0.393 | 0.811 / 0.756 / 0.791 |
| siamese_hz_fires | 0.419 / 0.410 / 0.422 | 0.733 / 0.704 / 0.745 |
| siamese_hztype_fires | 0.403 / 0.390 / 0.395 | 0.728 / 0.687 / 0.743 |

Aggregated against plain siamese with
`python -m xbd_damage.aggregate --name hazard_<k> --group siamese=runs/siamese_<k>_s? siamese_hz=runs/siamese_hz_<k>_s? siamese_hztype=runs/siamese_hztype_<k>_s? --pairs siamese:siamese_hz siamese:siamese_hztype siamese_hz:siamese_hztype --out reports/results/hazard_fusion_<k>`.
Per-feature check with `python -m xbd_damage.fusion check --runs "runs/siamese_hz*" --force`
(writes `context_check.json` in each run). Hazard against population (same head and dropout):
`--group population=runs/siamese_ctx_<k>_s? hazard=runs/siamese_hz_<k>_s? --pairs population:hazard
--out reports/results/hazard_vs_population_<k>`. TECHNICAL_NOTES Section 20.

## R24: other backbones and the RTX 3060 efficiency benchmark (queue `backbones`, finished 2026-11-20)

`siamese_{mobilenet_v3_large,efficientnet_b0,resnet34,resnet50}_michael_s0`: siamese with `--backbone <name>`,
michael held out, seed 0.

| run | test macro-F1 | val macro-F1 | queue time |
|---|---|---|---|
| siamese_mobilenet_v3_large_michael_s0 | 0.374 | 0.788 | (earlier session) |
| siamese_efficientnet_b0_michael_s0 | 0.351 | 0.810 | 49.9 min |
| siamese_resnet34_michael_s0 | 0.372 | 0.814 | 48 min |
| siamese_resnet50_michael_s0 | 0.392 | 0.806 | 68.5 min |

Queue times are with a second training sharing the GPU. Bootstrap against siamese ResNet-18 seed 0:
`python -m xbd_damage.aggregate --name backbones_michael --group resnet18=runs/siamese_michael_s0
resnet34=... resnet50=... mobilenet_v3=... efficientnet_b0=... --pairs resnet18:<each> --out
reports/results/backbones_michael`.

Efficiency, GPU idle, mains power, one process:

```powershell
python -m xbd_damage.efficiency --shards data/crops --test-disasters hurricane-michael --runs `
  post_only=runs/post_only_michael_s0 early=runs/early_michael_s0 siamese_resnet18=runs/siamese_michael_s0 `
  siamese_resnet34=runs/siamese_resnet34_michael_s0 siamese_resnet50=runs/siamese_resnet50_michael_s0 `
  siamese_mobilenet_v3=runs/siamese_mobilenet_v3_large_michael_s0 siamese_efficientnet_b0=runs/siamese_efficientnet_b0_michael_s0 `
  --out reports/results/efficiency_laptop
```

`efficiency.py` now also records GPU energy (nvidia-smi power sampled every 0.25 s) and the run's test
macro-F1. TECHNICAL_NOTES Section 27.

## R25: footprint mask channel and 128 px crops (queue `mask`, not run yet)

Design and commands in TECHNICAL_NOTES Section 28. Shards: `data\crops128`, built with
`python -m xbd_damage.crops --index data\index.csv --out data\crops128 --size 128 --mask`
(same 10,000-per-disaster sample, seed 0, as `data\crops`).
If the runs are done on Colab with 96 px crops (TECHNICAL_NOTES Section 28, "Running it on Colab"),
the names are `siamese_mask96_*` / `siamese_c96_*` and the crops column is 96.

| run | crops | mask | test macro-F1 | val macro-F1 | queue time |
|---|---|---|---|---|---|
| siamese_mask128_michael_s0 | 128 | yes | | | |
| siamese_mask128_fires_s0 | 128 | yes | | | |
| siamese_c128_michael_s0 | 128 | no | | | |
| siamese_c128_fires_s0 | 128 | no | | | |
| siamese_mask128_michael_s1 | 128 | yes | | | |
| siamese_mask128_fires_s1 | 128 | yes | | | |
| siamese_c128_michael_s1 | 128 | no | | | |
| siamese_c128_fires_s1 | 128 | no | | | |
| siamese_mask128_michael_s2 | 128 | yes | | | |
| siamese_mask128_fires_s2 | 128 | yes | | | |
| siamese_c128_michael_s2 | 128 | no | | | |
| siamese_c128_fires_s2 | 128 | no | | | |

Size x crowding breakdown: `reports/results/footprint_{michael,fires}.md`.

## R26: validation on hurricane-matthew (queue `pc`, started 5 Dec 2026 on the RTX 3060 laptop)

Protocol fixed on 5 Dec 2026 before any run (TECHNICAL_NOTES Section 29): matthew = validation
disaster for every decision, never trained on; old val tiles kept out of training and only recorded.
Runs: `<model>_mval_<setting>_s<seed>` (18), `siamese_mval_{mask96,c96}_<setting>_s<seed>` (12),
`{post_only,siamese}_michael_nofloods_s{1,2}` (old setup, 4). Results are copied per run to
`reports/runs/<run>/` (`run_queue.ps1 -CopyResults`, no git; we commit them by hand after looking at
them); the summary is `reports/results/val_protocol.md`.

Which machine runs what: the RTX 3060 laptop (Karim H.) runs `first`, `mval`, `nofloods_seeds` and
later `refit`; Karim Z.'s RTX 3050 Ti laptop runs `mval_mask` (it has the 96 px mask crops).

**First run, `siamese_mval_michael_s0` (queue `first`, 5 Dec 23:17).** Works end to end: 87 s per epoch,
GPU 87 to 92% busy, about 9% of the time waiting for data (FastBatches), 13.4 min of training. Split
as intended: train 58,797 buildings (no matthew, no michael, no val tiles), matthew 10,000, michael
10,000, val tiles 6,476.

| epoch chosen by | epoch | matthew val | tile val | michael test | test, 3 classes |
|---|---|---|---|---|---|
| matthew (official) | 1 | 0.246 | | 0.288 | 0.389 |
| tiles (recorded only) | 8 | | 0.681 | 0.302 | |
| old run `siamese_michael_s0` (matthew in training) | | | | 0.358 | |

What stands out: without matthew the michael training set keeps only 1,565 minor-damage buildings
(2.7%, loss weight 1.74). The model almost never predicts minor: 3 of matthew's 4,950 and 6 of
michael's 2,288 minor buildings. Minor F1 is about 0 on both, so matthew macro-F1 stays between 0.21
and 0.25 for all 10 epochs and the chosen epoch (1) is close to noise. TECHNICAL_NOTES Section 29.

**Overnight queue (5 to 6 Dec, 23:17 to 03:50, RTX 3060).** All 22 runs finished with exit 0 and are
copied to `reports/runs/`. mval: 10 to 17 min per run, GPU 77 to 88% busy. No-floods seeds (torch
loader like seed 0): 12 to 16 min, GPU 40 to 58%.

| model | michael test (matthew's epoch) | test if tiles chose | old test | fires test (matthew's epoch) | test if tiles chose | old test |
|---|---|---|---|---|---|---|
| post_only | 0.315 ± 0.053 | 0.340 ± 0.010 | 0.362 ± 0.017 | 0.280 ± 0.030 | 0.289 ± 0.023 | 0.359 ± 0.023 |
| early | 0.300 ± 0.010 | 0.307 ± 0.011 | 0.373 ± 0.015 | 0.345 ± 0.002 | 0.351 ± 0.014 | 0.371 ± 0.019 |
| siamese | 0.290 ± 0.016 | 0.303 ± 0.007 | 0.359 ± 0.011 | 0.359 ± 0.040 | 0.383 ± 0.010 | 0.407 ± 0.006 |

matthew val: michael 0.238 to 0.244 for all three models, fires early 0.316 vs 0.28 for the other two.
Tile val (recorded) 0.65 to 0.69 everywhere. Final model by the fixed rule: michael post_only, 8 epochs
(a tie: siamese 0.244, post_only 0.243 on matthew, the rule takes the cheaper one); fires early, 6 epochs. Full tables:
`reports/results/val_protocol.md`.

No-floods seeds 1 and 2: `post_only_michael_nofloods_s1/s2` 0.363 / 0.336, `siamese_michael_nofloods_s1/s2`
0.361 / 0.373. Over 3 seeds: `reports/results/nofloods_michael.md` (aggregate) and
`reports/results/nofloods_seeds.md` (`scripts/nofloods_major_f1.py`, per-seed paired bootstrap on
macro-F1 and major-damage F1).

Code fixes on 6 Dec: `val_protocol` gave the refit epochs pooled over both settings, but the rule says
median over the 3 seeds of one setting; it now gives them per setting and applies the model rule itself
(`pick_final`, with a test). 65 tests pass.

## R27: final refit (queue `refit`, 6 Dec 2026, 10:49 to 11:36, RTX 3060)

The models the rule picked in R26, trained on all training disasters with matthew included, the last
epoch kept, seeds 0 to 2, results copied to `reports/runs/` (`-CopyResults`, no git):

```
run_queue.ps1 -Set refit -RefitModel post_only -RefitEpochs 8 -RefitSettings michael -CopyResults
run_queue.ps1 -Set refit -RefitModel early -RefitEpochs 6 -RefitSettings fires -CopyResults
```

| run | test macro-F1 | tile val at the last epoch (logged only) | time |
|---|---|---|---|
| final_post_only_michael_s0 / s1 / s2 | 0.345 / 0.378 / 0.350 | 0.801 / 0.724 / 0.739 | 10.1 / 8.8 / 8.7 min |
| final_early_fires_s0 / s1 / s2 | 0.380 / 0.365 / 0.395 | 0.725 / 0.665 / 0.716 | 6.3 / 6.3 / 6.5 min |

Means: michael 0.357 ± 0.018, fires 0.380 ± 0.015. Comparison with the old and the matthew runs
(`xbd_damage.aggregate`): `reports/results/final_michael.md` and `final_fires.md`. TECHNICAL_NOTES
Section 29.
