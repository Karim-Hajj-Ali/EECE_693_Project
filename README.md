# Post-disaster building damage assessment (xBD)

EECE 693 (Neural Networks) term project, AUB. We estimate per-building damage severity
(`no-damage`, `minor-damage`, `major-damage`, `destroyed`) from **pre- and post-disaster satellite imagery**
and study how well models trained on some disasters generalise to **disasters never seen in training**.

See [`docs/PLAN.md`](docs/PLAN.md) for design decisions and open tasks, and
[`docs/DATA.md`](docs/DATA.md) for how to obtain xBD.

## Quick start

```bash
pip install -r requirements.txt
export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH="src"

make test                        # unit tests (no GPU, no dataset)
make smoke                       # whole pipeline on SYNTHETIC data, ~1 min on CPU
```

`make smoke` trains for a handful of steps just to prove the plumbing works. Its numbers are meaningless.

## Pipeline on real xBD

```bash
# 1. index every building + cache pre/post crops (one shard per disaster)
python -m xbd_damage.index --root data/xbd --out data/index.csv
python -m xbd_damage.crops --index data/index.csv --out data/crops --size 64

# 2. exploratory data analysis (figures -> reports/figures)
python -m xbd_damage.eda --index data/index.csv --shards data/crops --out reports

# 3. classical baselines (no GPU)
python -m xbd_damage.baseline --shards data/crops --test-disasters <held-out disaster> --out runs/baseline

# 4. deep models: post_only | early | siamese   (GPU recommended, e.g. Colab/Kaggle)
python -m xbd_damage.train --shards data/crops --model siamese --test-disasters <held-out disaster> \
    --epochs 10 --upsample 128 --out runs/siamese

# 5. error analysis (confusion matrices, per-disaster / per-size F1, confident-error gallery)
python -m xbd_damage.evaluate --run runs/siamese --shards data/crops --out reports/siamese
```

`<held-out disaster>` is one or more disaster names exactly as printed by step 2 (e.g. space separated).

## Stage 2 (final report experiments)

Everything below was run on one laptop (RTX 3060 6 GB, Windows, `workers 0`). Results and exact
commands are in `docs/EXPERIMENT_LOG.md` (R11 onwards) and the plain-language write-up is in
`docs/STAGE2_RESULTS.md`.

```powershell
$env:PYTHONPATH="src"
# all training runs (restart-safe: finished runs are skipped)
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set seeds       # 3 models x 2 settings x 3 seeds + from-scratch
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set extras      # label noise, no-floods, random split, learning curve
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set multimodal  # siamese + population context

# seed averages, ensembles, bootstrap, calibration, risk-coverage
python -m xbd_damage.aggregate --name michael --group post_only=runs/post_only_michael_s? early=runs/early_michael_s? `
    siamese=runs/siamese_michael_s? --baseline reports/results/baseline_michael.json `
    --pairs post_only:early post_only:siamese --out reports/results/seeds_michael

# corruptions, colour matching, adversarial attacks (no retraining)
python -m xbd_damage.robustness run --runs "runs/*_michael_s?" "runs/*_fires_s?"
python -m xbd_damage.robustness report --name michael --group post_only=runs/post_only_michael_s? `
    early=runs/early_michael_s? siamese=runs/siamese_michael_s? --shards data/crops --out reports/results/robustness_michael

# population context (GHSL 2015) and the multimodal checks
python -m xbd_damage.ghsl features --raster data/ghsl/<...>.tif --out data/context_ghsl.csv
python -m xbd_damage.ghsl report --out reports/results/ghsl_context
python -m xbd_damage.fusion check --runs "runs/siamese_ctx_*"

# failure analysis by acquisition conditions, and the human labelling study
python -m xbd_damage.failure_analysis --group siamese=runs/siamese_michael_s? --name michael --out reports/results/failures_michael
python -m xbd_damage.human_eval make      # then open reports/human_eval/label_buildings.html
python -m xbd_damage.human_eval score --model-runs siamese=runs/siamese_*_s?

# footprint mask channel + 128 px crops (TECHNICAL_NOTES Section 28)
# on Colab: notebooks/colab_mask.ipynb with scripts/run_queue.sh (96 px crops, see Section 28)

# validation on hurricane-matthew (TECHNICAL_NOTES Section 29); training PC: docs/PC_SETUP.md
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set pc -CropSize 96 -ShardsBig data\crops96 -PushResults
python -m xbd_damage.val_protocol --runs runs
python -m xbd_damage.crops --index data/index.csv --out data/crops128 --size 128 --mask
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set mask
python -m xbd_damage.footprint_analysis --shards data/crops128 --name michael `
    --group base64="runs/siamese_michael_s?" crop128="runs/siamese_c128_michael_s?" mask128="runs/siamese_mask128_michael_s?" `
    --out reports/results/footprint_michael
```

## Layout

```
src/xbd_damage/
  labels.py     xBD JSON/WKT parsing
  index.py      raw xBD -> building index (CSV)
  crops.py      per-building pre/post crops cached as npz shards (--mask: + footprint mask, crowding)
  splits.py     held-out-disaster test split + tile-level validation split
  metrics.py    macro-F1, xView2-style damage F1, confusion matrix, per-disaster metrics
  baseline.py   majority class / logistic regression / gradient boosting on change features
  datasets.py   PyTorch dataset (paired augmentation)
  models.py     ResNet-18 post_only / early fusion / siamese late fusion
  train.py      training + evaluation on unseen disasters
  evaluate.py   post-hoc error analysis
  compare.py    comparison table across runs + paired tile-level bootstrap between models
  pre_ablation.py   test-time check whether a model uses the pre image (black / shuffled pre crop)
  major_analysis.py which training disasters supply each class; nearest-neighbour diagnosis of a class
  osm_coverage.py   how complete OpenStreetMap was before each event (ohsome API; multimodal plan)
  gradcam.py        Grad-CAM saliency grids + "how much saliency is on the building" statistics
  efficiency.py     params, epoch time, peak GPU memory, latency (GPU/CPU), test-set time per model
  aggregate.py      seeds -> mean ± sd, seed ensemble, bootstrap, calibration (ECE), risk-coverage
  robustness.py     image corruptions, colour matching, FGSM / PGD / "hide the damage" attacks
  failure_analysis.py  test accuracy by tile edge, building size and image acquisition
  footprint_analysis.py  footprint-mask experiment: scores by building size and crowding, paired bootstrap
  batches.py    fast training batches (whole batches from memory, augmentation on the GPU)
  val_protocol.py  matthew validation vs tile validation: rankings, rank correlation, epoch choice
  ghsl.py           GHSL 2015 population around each building (+ population-only baseline)
  fusion.py         late fusion of the image model with the population context, missing-context check
  human_eval.py     labelling page for people + scoring (kappa) against xBD and the model
  eda.py        dataset statistics and figures
  synth.py      synthetic xBD-format data for smoke tests only
scripts/        run_queue.ps1 (overnight training queues), run_queue.sh (same queues on Linux / Colab)
tests/          pytest suite
docs/           plan, data instructions, experiment log
```

## Status

Stage 1 and stage 2 are done (see [`docs/STAGE2_RESULTS.md`](docs/STAGE2_RESULTS.md)); the footprint-mask
experiment, leave-one-disaster-out and the final model are still to run. Every real-data run is in
[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
