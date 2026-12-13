# Stage 2 results (after the progress report)

This file is the short version of what we added after the progress report, with pointers to the
long version. Details and all tables are in `TECHNICAL_NOTES.md` Sections 15 to 27, and every run
with its command is in `EXPERIMENT_LOG.md` (R11 onwards).

All of this was run on one laptop (RTX 3060 6 GB) with `scripts\run_queue.ps1`, usually two trainings
at once. Run folders are in `runs\` and data in `data\`, both git-ignored as before.

## The main takeaways

1. **Seeds matter more than we thought.** With 3 seeds per model the spread is 0.01 to 0.02 macro-F1,
   which is as large as most of the gaps in the progress report. The ranking on michael flipped:
   early fusion is now the best there (0.373 ± 0.015) and siamese is tied with post_only.
2. **The pre image clearly helps on the fires.** siamese beats post_only by +0.050 macro-F1
   (95% CI +0.039 to +0.060, all 3 seeds agree) and is the most stable model (sd 0.006).
3. **Calibration depends on the disaster.** Well calibrated on the fires (ECE 0.03), badly
   overconfident on michael (ECE 0.13 to 0.18). You can't tell which case you're in without labels.
4. **Robustness:** the siamese model degrades the least under image corruptions on michael. Noise is
   the worst corruption for everyone. Colour matching cuts false alarms but also hides real damage.
   No model survives adversarial attacks: a targeted attack at 2/255 hides ~100% of the damage.
5. **Multimodal (GHSL population):** a negative result. Population alone is near the majority-class
   level, the fused model is +0.009 on michael (CI includes 0) and -0.020 on the fires, and taking the
   population away at test time changes only 1 to 4% of predictions. The model learns to ignore it.
6. **Failure analysis:** small buildings, crops at the tile edge and older or more oblique pre images
   are where the errors pile up (Section 18).

| held out | model | macro-F1 (3 seeds) | ensemble |
|---|---|---|---|
| michael | post_only | 0.362 ± 0.017 | 0.363 |
| michael | early | **0.373 ± 0.015** | **0.387** |
| michael | siamese | 0.359 ± 0.011 | 0.365 |
| michael | siamese + population | 0.370 ± 0.009 | 0.374 |
| fires | post_only | 0.359 ± 0.023 | 0.371 |
| fires | early | 0.371 ± 0.019 | 0.382 |
| fires | siamese | **0.407 ± 0.006** | **0.421** |
| fires | siamese + population | 0.384 ± 0.020 | 0.401 |

## Update, 14 Nov: finished since the first version of this page

Everything that was listed here as unfinished on 11 Nov is now done, except the backbones, and
written up in TECHNICAL_NOTES:

- test-time batch-norm adaptation on all 18 seed models (Section 19)
- terrain and hazard-footprint context layers, a second modality (Section 20)
- siamese trained from scratch vs ImageNet weights (Section 21)
- robustness suite on all 3 seeds, which corrects one seed-0 claim (Section 22)
- label noise 10 / 20 / 40%, 3 seeds each (Section 23)
- training without the three flood disasters (Section 24)
- random tile split vs held-out disaster (Section 25)
- learning curve with 10 / 25 / 50% of the training tiles (Section 26)

## Update, 20 Nov: hazard context and backbones finished

- **The second modality works.** Terrain + hazard footprint context on top of siamese: michael
  0.393 ± 0.021 vs 0.359 (ensembles +0.029 [+0.017, +0.039], every seed up), fires 0.417 ± 0.006 vs
  0.407 (+0.009 [+0.003, +0.015]). Against the population context with the same architecture it's
  +0.020 on michael and +0.029 on the fires. Switching feature groups off at test time shows the
  hazard distance does most of the work on michael; on the fires terrain and hazard matter about
  equally. The hazard-type one-hots hurt, so we keep the version without them. TECHNICAL_NOTES
  Section 20.
- **Backbones (one seed each, michael):** ResNet-50 0.392 (+0.034 [+0.020, +0.049] over ResNet-18),
  ResNet-34 0.372, MobileNetV3 0.374, EfficientNet-B0 0.351. Validation can't tell them apart.
- **Efficiency on the RTX 3060, now with energy:** ResNet-50 costs 2.2x the training time and 2.4x
  the energy of ResNet-18 but still scores a 10k-building disaster in 16 s. MobileNetV3 has 8x fewer
  FLOPs yet is slower on the GPU. Adding the context gets the same +0.03 as ResNet-50 for almost no
  cost. TECHNICAL_NOTES Section 27, with a table of which model fits which deployment situation.

## Update, 6 Dec: validation on hurricane-matthew (answers the GA feedback)

- **Matthew val vs tiles.** 18 runs (3 models x 3 seeds x 2 settings), matthew never trained on and
  used to pick the epoch. Tiles still say 0.65 to 0.69, matthew says 0.24 to 0.32, the test is 0.28 to
  0.36. Matthew gives a realistic estimate of performance on an unseen disaster (always a bit below the
  test, by 0.00 to 0.08), but it does not choose models or epochs better than the tiles: Spearman with
  test -0.67 on michael (roughly backwards) and +0.17 on the fires, and the tiles' epoch scored higher on
  test in both settings (+0.015 and +0.013). On michael matthew's score mostly measures minor damage
  (matthew is 49.5% minor and the model barely predicts it), so it is flat and its epoch picks are noise.
- **Official numbers (matthew's epoch):** michael post_only 0.315 ± 0.053, early 0.300 ± 0.010, siamese
  0.290 ± 0.016; fires post_only 0.280 ± 0.030, early 0.345 ± 0.002, siamese 0.359 ± 0.040. About
  0.02 to 0.07 lower than before, mostly because matthew is gone from training (it holds most of
  the minor damage).
- **Final model by the fixed rule:** michael post_only (8 epochs), fires early (6 epochs), refit with
  matthew back in training: **michael 0.357 ± 0.018 (3 classes 0.465), fires 0.380 ± 0.015 (3 classes
  0.507)**. Same level as the old tile-selected runs, but now nothing was picked on test. Adding matthew
  back gives +0.034 (michael) and +0.024 (fires) over the matthew-validated runs. The michael pick is a
  tie (0.001 apart on matthew, the rule took the cheaper model). On the fires the old siamese (0.407)
  would have been better, but matthew picked early and we kept to the rule; matthew rewards minor
  damage, which the fire test barely has. The final michael model is badly calibrated (ECE 0.178).
- **Hazard context warning:** the fires result (0.417) uses final fire perimeters, close to a label proxy,
  so it's a possible leak, and it was kept after looking at test. Exploratory only, not in the final model.
- **No floods, 3 seeds:** macro-F1 unchanged. Siamese major-damage F1 0.111 → 0.179 (up in every
  seed, CI excludes 0 in 2 of 3), post_only mixed. Without the floods siamese simply predicts major
  more often, which helps major F1 and costs minor. TECHNICAL_NOTES Section 29, run log R26/R27.

## Not started yet

- **footprint mask (25 Nov):** the model gets the building's own footprint as a 4th input channel, so it
  knows which house in the crop to judge, and the crops are stored at 128 px. Code is in, runs are not:
  build `data\crops128` (`python -m xbd_damage.crops --index data\index.csv --out data\crops128 --size 128 --mask`),
  then queue `mask` (12 runs), then `xbd_damage.footprint_analysis` for the breakdown by building size and
  crowding. TECHNICAL_NOTES Section 28. This could change which image model the final model builds on,
  so it should finish before the final-model runs. On Colab: `notebooks/colab_mask.ipynb` (96 px crops,
  3 sessions of 4 runs, results on Drive).
- leave-one-disaster-out, post_only and siamese, 18 runs (queue `lodo`)
- final model: ResNet-50 and/or the hazard context, chosen on a validation disaster (not on michael
  or the fires), then 3 seeds
- ResNet-50 seeds 1 and 2, so its gain is not a one-seed result
- rank-population seeds 1 and 2 (low priority, GHSL is already a negative result)

To run the LODO sweep (finished runs are skipped, about 35 to 45 min per run on the 3060). A second
copy started with `-Reverse` shares the runs with the first:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set lodo
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set lodo -Reverse
```

## Where the new outputs are

| what | files |
|---|---|
| seed summaries, bootstrap, calibration | `reports/results/seeds_{michael,fires}.{md,json}`, `reports/figures/seeds_*` |
| robustness | `reports/results/robustness_{michael,fires}[_ctx].{md,json}`, `reports/figures/robustness_*` |
| population context | `reports/results/ghsl_context.{md,json}`, `reports/figures/ghsl_*` |
| failure analysis | `reports/results/failures_{michael,fires}.{md,json}`, `reports/figures/failures_*` |
| human evaluation tool | `reports/human_eval/label_buildings.html`, `reports/human_eval/sample_key.csv` |

## New code

| module | what it does |
|---|---|
| `xbd_damage.aggregate` | mean ± sd over seeds, seed ensembles, paired bootstrap, ECE / NLL / Brier, reliability and risk-coverage plots |
| `xbd_damage.robustness` | corruptions, colour matching and adversarial attacks on trained checkpoints |
| `xbd_damage.ghsl` | GHSL population features per building, EDA, population-only baseline (run C) |
| `xbd_damage.fusion` | late-fusion model (images + context MLP) and the context-removed check (run D) |
| `xbd_damage.failure_analysis` | errors by building size, tile edge padding and image metadata |
| `xbd_damage.human_eval` | builds the labelling page and scores people against xBD and the model |
| `models.py` | now supports other backbones (ResNet-34/50, MobileNetV3, EfficientNet-B0) and counts FLOPs |
| `train.py` | new flags: `--backbone`, `--label-noise`, `--exclude-train`, `--random-split`, `--train-frac`, `--context*` |
| `scripts/run_queue.ps1` | runs a list of trainings one after the other, skips finished ones |

`labels.py` now also reads the building centroid and image metadata (off-nadir, dates, sun
elevation), so **`data/index.csv` has to be rebuilt** with
`python -m xbd_damage.index --root data/xbd --out data/index.csv` before the
GHSL and failure-analysis steps work on another machine. Tests: `pytest tests` (40 pass).

## Human evaluation (needs the three of us, about 20 minutes each)

This is the "human-centred evaluation" part of the rubric. The idea: if people looking at the same
64 px crops can't agree on minor vs major damage either, then part of the model's error is the task
itself and not the model.

1. Open `reports/human_eval/label_buildings.html` in any browser (it works offline, nothing to install).
2. Type your initials, then label all 120 buildings (pre image left, post image right). Keyboard
   shortcuts 1 to 4 pick the class and the arrow keys move between buildings. Progress is saved in
   the browser, so you can close it and come back. Don't look anything up, just go with your first
   impression.
3. Click "Download my answers" and put the CSV in `reports/human_eval/answers/`.
4. When all three files are there, run:

```powershell
$env:PYTHONPATH = "src"
python -m xbd_damage.human_eval score --dir reports/human_eval `
    --model-runs siamese="runs/siamese_*_s?" post_only="runs/post_only_*_s?" --fig-dir reports/figures
```

That gives each person's accuracy against xBD, Cohen's and Fleiss' kappa between us, and the model on
the exact same 120 buildings (`reports/figures/human_eval.png`). The true labels are only in
`sample_key.csv`, not in the HTML, so nobody can peek by accident. One note: the HTML embeds the
240 crops as images, so it counts as derived xBD data (non-commercial license). Probably fine in a
private repo, but don't post it publicly.
