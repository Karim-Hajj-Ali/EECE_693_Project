# Technical notes

Plain-language notes on what was done, why, and what the numbers say, so the report can be written
from them. Exact commands and full metric tables are in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md); raw
`results.json` copies are in `reports/results/`.

## 1. Data actually used

- Source: xBD (pre/post satellite tiles, building polygons, 4 damage labels). The full index has
  159,794 buildings in 10 disasters (`reports/eda_summary.json`).
- For training and testing we cache a 64x64 crop of each building, pre and post, with 1.5x the
  building's size as context. To keep runs manageable we **cap each disaster at 10,000 buildings**
  (uniform random sample, seed 0). This keeps the class mix *inside* each disaster but changes how much
  each disaster counts overall (e.g. mexico-earthquake goes from 32,196 to 10,000 buildings).
- After capping: **85,273 buildings**, 71.3% no-damage.

| disaster | buildings | no-damage | minor | major | destroyed |
|----------|-----------|-----------|-------|-------|-----------|
| guatemala-volcano | 682 | 639 | 9 | 9 | 25 |
| hurricane-florence | 6,120 | 4,689 | 132 | 1,245 | 54 |
| hurricane-harvey | 10,000 | 5,002 | 1,203 | 3,623 | 172 |
| hurricane-matthew | 10,000 | 1,932 | 4,950 | 1,461 | 1,657 |
| hurricane-michael | 10,000 | 6,527 | 2,288 | 854 | 331 |
| mexico-earthquake | 10,000 | 9,957 | 35 | 6 | 2 |
| midwest-flooding | 8,471 | 8,128 | 149 | 119 | 75 |
| palu-tsunami | 10,000 | 8,196 | 0 | 180 | 1,624 |
| santa-rosa-wildfire | 10,000 | 7,215 | 64 | 44 | 2,677 |
| socal-fire | 10,000 | 8,546 | 83 | 51 | 1,320 |

## 2. Evaluation protocol

- **Test = whole disasters never seen in training.** This measures what matters in practice: a new
  disaster happens and the model must work on it without retraining.
  - Main setting: hold out **hurricane-michael** (10,000 buildings, all four classes well represented).
  - Second setting: hold out **both fires** (santa-rosa-wildfire + socal-fire, 20,000 buildings).
  - We do not use mexico-earthquake, palu-tsunami or guatemala-volcano as test sets: some damage
    classes have almost no buildings there (e.g. 2 destroyed in mexico, 0 minor in palu).
- **Validation = 10% of the tiles of the training disasters.** Split by tile (whole satellite image),
  so neighbouring buildings from the same image never land on both sides.
- **Metrics:**
  - *Macro-F1*: average of the per-class F1 scores. Every class counts equally, so the 71% no-damage
    majority can't hide failures on the damage classes. Our headline metric.
  - *Damage-F1*: harmonic mean of the per-class F1s (the xView2 challenge's damage score, computed on
    the given footprints, so there's no localisation part). The harmonic mean is pulled towards the
    worst class, so it collapses to ~0 whenever any one class is badly predicted.
  - *Accuracy*: reported, but misleading here. Predicting "no-damage" for everything already gets
    65% on michael and 79% on the fires.
  - *Ordinal MAE*: mean distance between true and predicted class on the 0-3 scale (a destroyed
    building called no-damage costs 3, called major-damage costs 1).

### Metric fix (2026-11-02)

Before this fix, macro-F1 and damage-F1 always averaged over all 4 classes. If a test set had **no
building** of some class, that class got F1 = 0 automatically, which pulled macro-F1 down and forced
damage-F1 to exactly 0, even though the model can't be judged on a class that isn't there. Now both
averages only use classes that appear in the test set, and `results.json` lists them under
`scored_classes`. Wrong predictions *into* a missing class still count, because they lower the recall
of the class the building really belongs to. This matches scikit-learn's behaviour when it is given
only the labels present.

Impact: **none on the headline numbers so far**, since michael and the fires contain all 4 classes.
It does matter for breakdowns on smaller subsets (per disaster, per building-size bin), e.g.
palu-tsunami has no minor-damage buildings in our crops.

## 3. Classical baselines

Purpose: a reference that the neural networks must beat, using no deep learning.

- **majority_class**: always predicts no-damage.
- **Hand-crafted change features** (34 numbers per building) computed from the pre and post crops:
  per-channel mean/std of pre, post and |post − pre|; mean and max of the grey-level difference;
  difference at the centre (the building) vs the border (surroundings); edge energy before/after and
  its ratio; pre/post correlation; an 8-bin brightness histogram of the post image.
  - **logreg_features**: logistic regression on standardised features.
  - **gbdt_features**: histogram gradient-boosted trees (200 iterations).
  - Both use `class_weight="balanced"` so rare classes are not ignored.
- Implementation note: features are computed in chunks of 2,048 buildings. Converting all 85k crops to
  float at once needs ~8 GB of RAM, more than the machine had free.

### Results (test = unseen disaster)

| model | test | macro-F1 | damage-F1 | acc | F1 no / minor / major / destroyed |
|-------|------|----------|-----------|-----|-----------------------------------|
| majority_class | michael | 0.1975 | 0.0000 | 0.6527 | 0.790 / 0 / 0 / 0 |
| logreg_features | michael | 0.2639 | 0.1610 | 0.3816 | 0.538 / 0.288 / 0.077 / 0.152 |
| gbdt_features | michael | 0.2770 | 0.1651 | 0.4319 | 0.622 / 0.253 / 0.084 / 0.148 |
| majority_class | fires | 0.2204 | 0.0000 | 0.7881 | 0.882 / 0 / 0 / 0 |
| logreg_features | fires | 0.3372 | 0.0262 | 0.5883 | 0.736 / 0.011 / 0.017 / 0.585 |
| gbdt_features | fires | 0.3558 | 0.0334 | 0.6910 | 0.840 / 0.015 / 0.021 / 0.548 |

### What the numbers say

1. **Big drop from seen to unseen disasters.** gbdt gets macro-F1 0.592 on validation (other tiles
   of the training disasters) but 0.277 on michael; logreg drops from 0.507 to 0.264. Fires: 0.537 →
   0.356 (gbdt). Hand-crafted change features learned on some disasters transfer poorly to a new one.
   This is the core difficulty of the project.
2. **On michael the feature models over-predict damage.** gbdt labels 3,019 of the 6,527 truly
   undamaged buildings (46%) as damaged, so its accuracy (0.432) is *below* the majority baseline's
   (0.653) even though its macro-F1 is higher. Major-damage and destroyed are almost never recognised
   (F1 0.084 and 0.148).
3. **On the fires, "destroyed" is the only damage class the features catch** (F1 0.55-0.59). The fire
   test sets contain very few minor (147) and major (95) buildings, and their F1s are ~0.01-0.02.
   Because damage-F1 is a harmonic mean, those two classes push it to ~0.03. For the fires, macro-F1
   plus per-class F1 is a more informative summary than damage-F1.
4. gbdt is slightly better than logreg in both settings on macro-F1 (+0.013 on michael,
   +0.019 on fires).

## 4. Hardware and software setup

- Laptop GPU: **NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB VRAM**, driver 616.56 (supports CUDA up to
  13.4). 15 GB RAM (often only ~4 GB free), 16 logical CPU threads. Windows 11, Python 3.13.
- The `.venv` originally had the CPU-only PyTorch build (`2.15.0+cpu`). It was replaced on 2026-11-02
  with the official CUDA 13.4 build of the *same* versions (cu134 is the newest wheel index the driver
  supports; it has Windows wheels for both packages):

  ```powershell
  .\.venv\Scripts\python.exe -m pip uninstall -y torch torchvision
  .\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu134
  ```

  Result: `torch 2.15.0+cu134`, `torchvision 0.29.2+cu134`, `torch.cuda.is_available() == True`,
  device "NVIDIA GeForce RTX 3050 Ti Laptop GPU"; `pip check` reports no broken requirements.
  The bare `python` on this machine is the Windows Store stub, so use `.\.venv\Scripts\python.exe`
  (or activate the venv).
- Training settings for 4 GB VRAM: `--batch-size 64 --workers 0` (Windows). Mixed precision (AMP) is
  switched on automatically on GPU. If a run hits out-of-memory, lower the batch size first.

## 5. Deep models: setup and timing

All three models use an ImageNet-pretrained ResNet-18, crops upsampled from 64 to 128 px
(`--upsample 128`; at 64 px ResNet-18's last feature map would be only 2x2), AdamW (lr 3e-4,
weight decay 1e-4), cosine learning-rate schedule, cross-entropy with `sqrt` inverse-frequency class
weights (michael split: weights 0.43 / 1.21 / 1.23 / 1.13 for no / minor / major / destroyed), flip
and rot90 augmentation applied identically to pre and post, seed 0. The checkpoint with the best
validation macro-F1 is used for testing.

- `post_only`: sees only the post-disaster crop.
- `early`: pre and post stacked as one 6-channel image (pretrained first-layer filters copied to both halves and halved, so the initial response matches).
- `siamese`: the same encoder runs on pre and post separately; the head sees
  [features_pre, features_post, |features_post − features_pre|].

Timing of one training epoch (68,305 training buildings, batch 64, RTX 3050 Ti, AMP), measured with a
1-epoch run of each model:

| model | params | train time / epoch | epoch incl. validation | latency (batch 1) |
|-------|--------|--------------------|------------------------|-------------------|
| post_only | 11.18 M | 84.4 s | 90.3 s | 4.69 ms |
| early | 11.19 M | 89.2 s | 95.6 s | 4.75 ms |
| siamese | 11.57 M | 129.6 s | 138.1 s | 6.61 ms |

Siamese is ~1.5x slower because it runs the encoder twice per building. Based on this we train each
model for **10 epochs** (roughly 15 / 16 / 23 min).

## 6. post_only results (hurricane-michael held out)

10 epochs took 850 s of training. Validation macro-F1 was still slowly rising at epoch 10 (0.7996, the
best epoch, so that checkpoint is the one tested). Training curve and full tables: `EXPERIMENT_LOG.md`.

| model | macro-F1 | damage-F1 | acc | F1 no / minor / major / destroyed |
|-------|----------|-----------|-----|-----------------------------------|
| gbdt_features (best baseline) | 0.2770 | 0.1651 | 0.4319 | 0.622 / 0.253 / 0.084 / 0.148 |
| post_only | 0.3704 | 0.2457 | 0.5881 | 0.740 / 0.304 / 0.117 / 0.320 |

Figures (in `reports/figures/`): `post_only_michael_confusion_matrix.png`,
`post_only_michael_f1_by_area.png`, `post_only_michael_error_gallery.png`.

What the numbers say:

1. **The CNN beats every classical baseline** on the unseen hurricane: macro-F1 0.370 vs 0.277 for
   gbdt, damage-F1 0.246 vs 0.165, and it is better on every class.
2. **The seen-vs-unseen gap is still huge.** Validation macro-F1 is 0.800; on michael it's 0.370.
3. **Main failure: damaged buildings called undamaged.** 63% of minor-damage buildings (1,451 of
   2,288) and 54% of major-damage buildings (462 of 854) are predicted no-damage. Major-damage is the
   weakest class (recall 0.081, F1 0.117). Going the other way, 23% of truly undamaged buildings
   (1,528 of 6,527) are predicted as damaged, mostly as minor (1,254).
4. **Most mistakes are near-misses.** 76.8% of the 4,119 errors are off by exactly one damage level.
5. **Building size barely matters for macro-F1:** 0.352-0.365 across the four size quartiles.
   Accuracy is higher for the two larger quartiles (0.640 / 0.618 vs 0.539 / 0.556). We have not yet
   checked whether that is size itself or a different class mix per quartile (checkpoint 4).
6. **The 12 most confident mistakes** (error gallery) are all damaged buildings (11 minor, 1 major)
   predicted no-damage with probability that rounds to 1.00. Several crops sit at a tile edge
   (black padding). We will look at these more closely in the error-analysis checkpoint.

## 7. Is the pre-disaster image useful? (post_only vs early vs siamese, michael held out)

All three networks were trained with exactly the same split, seed (0), epochs (10), batch size (64),
input size (128) and loss. Only the way the pre image is used differs.

| model | macro-F1 | damage-F1 | acc | ordinal MAE | F1 no / minor / major / destroyed |
|-------|----------|-----------|-----|-------------|-----------------------------------|
| majority_class | 0.1975 | 0.0000 | 0.6527 | 0.4989 | 0.790 / 0 / 0 / 0 |
| logreg_features | 0.2639 | 0.1610 | 0.3816 | 0.9709 | 0.538 / 0.288 / 0.077 / 0.152 |
| gbdt_features | 0.2770 | 0.1651 | 0.4319 | 0.9122 | 0.622 / 0.253 / 0.084 / 0.148 |
| **post_only** | **0.3704** | **0.2457** | 0.5881 | **0.5309** | 0.740 / 0.304 / 0.117 / 0.320 |
| early | 0.3520 | 0.2450 | 0.5814 | 0.5369 | 0.736 / 0.317 / 0.140 / 0.215 |
| siamese | 0.3554 | 0.2309 | **0.5993** | 0.5733 | 0.757 / 0.225 / 0.118 / 0.321 |

(Table also in `reports/results/comparison_michael.md` / `.csv`.)

**Short answer: in this experiment, no. Adding the pre-disaster image did not improve the overall score
on the unseen hurricane.** post_only has the best macro-F1, damage-F1 and ordinal MAE.

How sure are we? We used a *paired bootstrap*: resample the 331 test tiles 1,000 times and score both
models on each resample. This shows how much the difference could move with a different set of test
buildings.

- early vs post_only: macro-F1 −0.018, 95% interval [−0.035, −0.001]. early is slightly worse, and the
  interval only just excludes zero.
- siamese vs post_only: macro-F1 −0.015, interval [−0.032, +0.003]. Not distinguishable from no difference.
- On damage-F1 all three differences have intervals that include zero.

What the pre image *does* change is which classes the model gets right:

- **siamese finds many more destroyed buildings:** recall 0.559 vs 0.329 for post_only (185 vs 109 of
  331). It also predicts "destroyed" much more often (821 times vs 350), so precision drops (0.225 vs
  0.311) and the F1 ends up the same (0.321 vs 0.320). In exchange it misses more minor damage
  (recall 0.178 vs 0.308).
- **early** is a little better on minor and major (F1 0.317 / 0.140 vs 0.304 / 0.117) and worse on
  destroyed (0.215 vs 0.320).
- On *validation* (seen disasters) all three are practically identical: macro-F1 0.7996 / 0.7998 / 0.7994.

Caveats to state in the report:

1. **One training seed per model.** The bootstrap only covers which test buildings we happen to have,
   not the randomness of training. Differences of ~0.02 macro-F1 could change with another seed, so
   multiple seeds are needed before claiming one model is better.
2. **One test disaster.** The pre image might matter more for other disaster types (e.g. fires, where
   whole buildings disappear). This should be re-checked on the fires setting.
3. Possible reasons the pre image didn't help here, **not yet tested**: crops are only 64x64 px
   (upsampled to 128), so fine roof changes may be lost; pre and post images may be slightly
   misaligned, which makes pixel-level change noisy; and all three models overfit the training
   disasters to the same degree (val ~0.80 vs test ~0.35-0.37), so the main bottleneck may be the
   shift between disasters rather than the input.
