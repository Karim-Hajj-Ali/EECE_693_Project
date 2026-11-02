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

## Layout

```
src/xbd_damage/
  labels.py     xBD JSON/WKT parsing
  index.py      raw xBD -> building index (CSV)
  crops.py      per-building pre/post crops cached as npz shards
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
  eda.py        dataset statistics and figures
  synth.py      synthetic xBD-format data for smoke tests only
tests/          pytest suite
docs/           plan, data instructions, experiment log
```

## Status

Stage 1 code is in place. Real-data results go in [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md).
