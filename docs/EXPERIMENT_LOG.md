# Experiment log

Record every real run here: date, command, held-out disasters, and the numbers from `results.json`.
Leave a row empty until it has been run. Numbers are copied from the run's `results.json` (4 decimals).

Data for all runs below: crops from `D:\xbd_work\crops` built with `--size 64 --max-per-disaster 10000`
(seed 0), i.e. **85,273 buildings** from 10 disasters. Validation = 10% of the *tiles* of the training
disasters (seed 0). Macro-F1 / damage-F1 average only over classes present in the test set
(see `docs/TECHNICAL_NOTES.md`); in all runs below all 4 classes are present.

## Summary (test = held-out disaster(s))

| date | model | test disasters | macro-F1 | damage-F1 | acc | notes |
|------|-------|----------------|----------|-----------|-----|-------|
| 2026-11-02 | majority_class | hurricane-michael | 0.1975 | 0.0000 | 0.6527 | always predicts no-damage |
| 2026-11-02 | logreg_features | hurricane-michael | 0.2639 | 0.1610 | 0.3816 | class_weight=balanced |
| 2026-11-02 | gbdt_features | hurricane-michael | 0.2770 | 0.1651 | 0.4319 | class_weight=balanced |
| 2026-11-02 | majority_class | santa-rosa-wildfire + socal-fire | 0.2204 | 0.0000 | 0.7881 | |
| 2026-11-02 | logreg_features | santa-rosa-wildfire + socal-fire | 0.3372 | 0.0262 | 0.5883 | |
| 2026-11-02 | gbdt_features | santa-rosa-wildfire + socal-fire | 0.3558 | 0.0334 | 0.6910 | |
| 2026-11-02 | post_only | hurricane-michael | 0.3704 | 0.2457 | 0.5881 | ResNet-18 pretrained, 10 ep, up128 |
|      | early | | | | | |
|      | siamese | | | | | |

## 2026-11-02 — classical baselines, hurricane-michael held out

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

## 2026-11-02 — post_only (ResNet-18), hurricane-michael held out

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

## 2026-11-02 — 1-epoch timing runs (michael split, not final results)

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

## 2026-11-02 — classical baselines, both fires held out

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
