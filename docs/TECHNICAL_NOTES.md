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

## 4. Hardware notes

- Laptop GPU: NVIDIA RTX 3050, 4 GB VRAM. The installed PyTorch (2.15.0+cpu) is CPU-only, so it can't
  use the GPU as installed.
- 15 GB RAM (often only ~4 GB free), 16 logical CPU threads.
