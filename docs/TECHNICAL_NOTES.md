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
2. **One test disaster.** The pre image might matter more for other disaster types. On the fires it
   does help (Section 9).
3. Possible reasons the pre image didn't help here, **not yet tested**: crops are only 64x64 px
   (upsampled to 128), so fine roof changes may be lost; pre and post images may be slightly
   misaligned, which makes pixel-level change noisy; and all three models overfit the training
   disasters to the same degree (val ~0.80 vs test ~0.35-0.37), so the main bottleneck may be the
   shift between disasters rather than the input.

## 8. Do the fusion models actually use the pre image? (test-time ablation)

Without retraining, we scored the test set again with the pre crop replaced by (a) a black image or
(b) the pre crop of a *different* random test building, and counted how many predictions change.
(b) is the cleaner test: the input still looks like a normal satellite image, just of the wrong
place. (a) is an unusual input, so part of its effect is just "strange input". post_only was
included as a sanity check: as expected, nothing changes (it never sees the pre image).

| model (test) | normal macro-F1 | black pre | other building's pre | predictions changed (other pre) |
|--------------|-----------------|-----------|----------------------|---------------------------------|
| early (michael) | 0.3520 | 0.2620 (−0.090) | 0.3248 (−0.027) | 36.4% |
| siamese (michael) | 0.3554 | 0.3242 (−0.031) | 0.3417 (−0.014) | 27.1% |
| siamese (fires) | 0.4027 | 0.3785 (−0.024) | 0.3505 (−0.052) | 40.1% |

Per-class detail is in `EXPERIMENT_LOG.md`. What this shows:

- **Both fusion models do use the pre image:** a wrong pre image changes 27-40% of their decisions.
- **On michael, using it barely pays off.** Swapping in the wrong building's pre image costs siamese
  only 0.014 macro-F1, even though 27% of predictions change. That fits Section 7: the pre image
  changes *which* buildings are called damaged but doesn't make the model more accurate overall.
- **early depends on the pre image more than siamese** on michael. With a black pre image it almost
  stops predicting damage (9,147 of 10,000 predicted no-damage, destroyed F1 falls from 0.215 to 0.024).
- **On the fires the pre image matters most:** the wrong pre image costs siamese 0.052 macro-F1 and
  changes 40% of predictions. That matches the next section.

## 9. Fires held out: post_only vs siamese

Same settings as on michael (seed 0, 10 epochs, batch 64, 128 px), with both fires as the test set.

| model | macro-F1 | damage-F1 | acc | F1 no / minor / major / destroyed |
|-------|----------|-----------|-----|-----------------------------------|
| gbdt_features | 0.3558 | 0.0334 | 0.6910 | 0.840 / 0.015 / 0.021 / 0.548 |
| post_only | 0.3626 | 0.0484 | 0.6177 | 0.779 / 0.028 / 0.023 / 0.621 |
| **siamese** | **0.4027** | 0.0469 | **0.7056** | 0.833 / 0.024 / 0.024 / **0.730** |

- **Here the pre image helps.** siamese beats post_only by +0.040 macro-F1, 95% bootstrap interval
  [+0.028, +0.051] over the 596 test tiles, and +0.088 accuracy [+0.067, +0.108]. The gain comes mainly
  from destroyed buildings (recall 0.652 vs 0.478, F1 0.730 vs 0.621) and from fewer undamaged
  buildings called damaged. Plausible reading: a burnt-down building is easiest to recognise by
  comparing with what stood there before. Still one seed, so to be confirmed with 3 seeds.
- post_only is barely better than gbdt on the fires (0.363 vs 0.356 macro-F1).
- **Damage-F1 is ~0.05 for every model** because the fire test set has only 147 minor and 95 major
  buildings, and both classes get F1 ≈ 0.02-0.03. Macro-F1 is the more useful summary here.
- socal-fire is much harder than santa-rosa (siamese macro-F1 0.337 vs 0.418; destroyed F1 0.425 vs 0.841).

## 10. Preliminary error analysis (checkpoint 4)

Based on the test predictions of all five deep runs. Figures in `reports/figures/`
(`*_confusion_matrix.png`, `*_f1_by_area.png`, `*_error_gallery.png`).

**Which classes fail.**
- *michael:* major-damage is the weakest class for every model (F1 0.117-0.140, recall 0.08-0.10).
  Most damaged buildings are called undamaged: e.g. post_only predicts no-damage for 63% of minor and
  54% of major buildings. Errors are mostly *under*-predictions (59% of post_only errors predict a
  lower class than the truth).
- *fires:* minor and major are essentially never right (F1 ≤ 0.03), but they are rare there. The
  bigger problem is the other way: **undamaged buildings are called major-damage** (post_only 2,956 of
  15,761, siamese 2,134). 72-75% of fire errors are *over*-predictions.

**Off-by-one share.** On michael most errors are near-misses: 76.8% (post_only), 76.3% (early) and
67.9% (siamese) of errors are off by exactly one level. siamese has more extreme errors (11.0% off
by three levels vs 5.7% for post_only), because it calls 365 undamaged buildings "destroyed". On the
fires only 46-47% of errors are off by one, since mistakes there often jump from no-damage to major.

**Building size.** Size quartiles are computed on the test buildings (michael edges 20 / 473 / 918 /
1,380 px²; fires 19 / 446 / 1,013 / 1,490 px²). **The class mix differs a lot by size**, so raw
accuracy by size is misleading: on michael 7.6% of the smallest quartile is destroyed vs 1.2% of the
third. With that in mind:
- *michael:* macro-F1 is flat across sizes for all three models (post_only 0.352-0.365). Accuracy is
  higher for larger buildings, partly because they contain fewer damaged buildings.
- *fires:* **small buildings fail most.** Macro-F1 in the smallest quartile is 0.306 (post_only) /
  0.331 (siamese) vs 0.37-0.43 for larger ones, and destroyed F1 there is only 0.47-0.48 vs 0.62-0.87.

**The 12 most confident mistakes** (error galleries; all have predicted probability ≥ 0.996).
- *michael:* for post_only and siamese, 11 of 12 are minor-damage called no-damage and 1 is
  major-damage called no-damage (early: 9 and 3). So the model is most confidently wrong on *subtle*
  damage. In several of these post crops a coloured patch is visible on the roof, but at 64 px we
  can't judge the damage ourselves. A few crops sit at a tile edge (black padding).
- *fires (siamese):* 5 are no-damage called major-damage, 3 destroyed called no-damage, 2 no-damage
  called destroyed. Visual impression (only 12 images): in several pairs the post crop is much brighter
  or more saturated than the pre crop, and two look like round tank-like structures. So
  differences between the two images unrelated to damage may be read as damage. A hypothesis to test
  (e.g. with colour normalisation between pre and post), not a finding.

## 11. Is the major-damage failure on michael linked to floods dominating major-damage in training?

**Hypothesis:** most training examples of "major damage" come from flood disasters, so the model
learns what flood damage looks like (buildings in water / mud) and doesn't recognise wind damage
(torn roofs, debris) as major. Evidence (michael split, `major_analysis`):

1. **Training major-damage is flood-dominated: a fact.** harvey, florence and midwest-flooding provide
   72.2% of all training major-damage buildings while being 32.2% of training buildings. The only
   other big source is matthew (wind, 23.4%).
2. **The model recognises major damage on flood disasters, not on the wind hurricane.** On validation
   tiles (seen disasters), post_only's major-damage recall is 0.93 on florence and 0.89 on harvey
   but 0.34 on matthew (56 buildings). siamese: 0.94, 0.85 vs 0.20. So even for a wind hurricane it was
   *trained on*, major damage is poorly recognised.
3. **Wrong "major" predictions on michael look like flood major-damage to the model.** For the 253
   buildings post_only wrongly calls major, 38.8% of their 10 nearest training neighbours (in the
   model's own feature space) are flood-disaster major-damage, vs 1.5% for undamaged michael buildings.
   harvey alone supplies 32.5% of those neighbours.
4. **Missed michael major-damage looks like undamaged buildings to the model.** Their neighbours are
   mostly no-damage (65%) and minor (27%), only 1.3% flood major-damage, and they come mainly from
   matthew (37%), i.e. the model places them among wind-hurricane buildings that are mostly undamaged.
5. **Visual check** (`reports/figures/major_gallery_post_only_michael.png`, 8 random examples per
   row): harvey/florence major-damage crops mostly show intact-looking roofs surrounded by dark water
   or mud. michael major-damage crops mostly show torn roofs (exposed orange decking) and debris
   without water. Small sample, our visual impression only.

**Verdict: partly supported, still a hypothesis.** Points 1-3 are consistent with "the model's
notion of major damage is flood-shaped". But point 3 doesn't hold for siamese: only 13.7% of its
wrong-major neighbours are flood major-damage, and they come mostly from matthew (44.5%). Point 2
also fits another explanation: the minor/major boundary for wind damage may be hard or inconsistently
labelled. Nearest neighbours are correlation, not cause. A direct test would be retraining
without the flood disasters, or reweighting major-damage by disaster type, and checking whether
michael major-damage recall changes. Not done yet.

## 12. Multimodal plan (summary; full plan in `MULTIMODAL_PLAN.md`)

- **Time rule:** every context layer must describe a time before each event. The events span
  2016-09-28 (matthew) to 2019 (midwest-flooding), not only 2017-2018.
- **OpenStreetMap before the events is too sparse:** for 6 of 10 disasters OSM had under 3% of the
  buildings xBD labels (michael: 421 OSM buildings vs 22,454 in xBD). Mapping then jumped right after
  the event (michael ×44 within 60 days), and that post-event data must not be used.
- **US-only inventories (FEMA USA Structures, USACE NSI)** can't cover matthew, palu, mexico and
  guatemala. FEMA USA Structures also has no footprint date (last updated April 2025), so we exclude it.
- **Proposed first modality:** GHSL population grid GHS-POP **R2015A**, 2015 epoch, 250 m (global, all
  10 disasters). It was published in 2016, before 9 of 10 events; matthew's order is unresolved and is
  handled by masking. The newer R2023A release was published in 2023, so it is only a robustness check.
  WorldPop can't replace it: its pre-event releases cover only Guatemala, Indonesia and Mexico, not the
  US. Fusion: a small MLP branch fused late with the CNN embedding, with modality dropout and
  with/without ablations.
- **Second extension:** hazard intensity (hurricane track distance, earthquake ShakeMap, fire perimeters),
  with explicit caveats that the versions available today are post-event reanalyses / final perimeters.

## 13. Where do the models look? Grad-CAM (checkpoint 5)

**Method.** Grad-CAM takes the last convolutional layer of the ResNet-18 and weights each feature map
by how much it increases the score of the predicted class. The result is a heat map: red = regions
that pushed the model *towards* its prediction. For siamese we get two maps, one for the pre image
and one for the post image (the shared encoder runs on each separately). Limitation: at 128 px input
the last layer is only 4x4, so the maps are coarse (each cell ≈ 16x16 px of the 64 px crop).

**Figures** (`reports/figures/`): `gradcam_michael_agree.png` / `gradcam_fires_agree.png` show buildings
both models get right and both get wrong; `gradcam_*_disagree.png` show buildings where only one
model is right. Per class, one *random* building from each group, so the figures are examples, not
a summary.

**Numbers: does saliency fall on the building or its surroundings?** The crop is centred on the
building with 1.5x context, so the building sits roughly in the central square of side 1/1.5 of the
crop. A uniform heat map would put 44.4% of its mass there. Over 1,000 random test buildings:

| setting | post_only | siamese (pre branch) | siamese (post branch) |
|---------|-----------|----------------------|-----------------------|
| michael | 48.1% | 38.3% | 38.9% |
| fires | 47.1% | 41.1% | 40.2% |

- **post_only looks slightly more at the building than a uniform map would** (47-48% vs 44.4%).
- **siamese looks more at the surroundings** (38-41%, below uniform), in both branches. An
  interpretation to test, not a finding: comparing pre with post may rely on context (neighbouring
  debris, burnt vegetation, scene alignment) as much as on the building itself.
- For siamese on michael, saliency is more centred on *destroyed* buildings (45% pre / 49% post) than on
  other classes (~38-39%). On the fires, the post branch is more centred when siamese is wrong (44.5%)
  than when right (38.6%).
- In 5.3% (michael) / 7.9% (fires) of buildings the siamese **pre** map is empty: nothing in the pre
  image pushes towards the predicted class. That's plausible for an undamaged pre image, since the
  evidence must come from the post image and the difference. Several examples in the figures are such
  cases, so the figures over-represent them.

**What the example grids show (visual impression, 16 buildings per setting):** on correctly
classified major-damage / destroyed buildings, post_only and the siamese post branch put their peak on
the debris at the building. Some maps light up the black padding at tile edges or a corner of the
crop, i.e. not the building. We have no quantitative measure of how often this happens.

**Caveats:** Grad-CAM shows which features increased the predicted score, not a causal explanation.
The "central square" is only an approximation of the footprint (small buildings get a minimum
32 px crop side, so they fill less than the central square). One seed per model.

## 14. Efficiency (checkpoint 6)

Measured on the laptop GPU (RTX 3050 Ti, 4 GB) **on mains power**, nothing else running, all three
models in one script with identical settings (batch 64, 128 px input, mixed precision for training,
fp32 for inference). The whole benchmark was run twice, the second time in reverse model order;
ranges below cover both runs. Full numbers: `EXPERIMENT_LOG.md`.

| model | parameters | checkpoint | training time / epoch (68k buildings) | peak GPU memory, training | throughput, batch 64 (GPU) | latency, 1 building (CPU) | score 10k test buildings incl. loading |
|-------|-----------|------------|----------------------------------------|---------------------------|----------------------------|---------------------------|----------------------------------------|
| post_only | 11.18 M | 42.7 MB | 85.8-87.0 s | 417-425 MB | 2,569-2,774 / s | 12.6-13.1 ms | 7.1-9.5 s |
| early | 11.19 M | 42.7 MB | 87.4-89.2 s | 442 MB | 2,403-2,539 / s | 12.1-13.7 ms | 7.4-9.2 s |
| siamese | 11.57 M | 44.2 MB | 129.9-131.3 s | 677-681 MB | 1,418-1,435 / s | 18.1-18.3 ms | 10.5-12.9 s |

What this shows:

- **The three models are the same size** (11.2-11.6 M parameters; siamese only adds a small head),
  but **siamese costs ~1.5x the training time and ~1.6x the GPU memory**, and has about half the
  batch throughput, because it runs the encoder on two images per building. early fuses the two images
  in the first layer, so it costs almost the same as post_only.
- **All models are cheap to run:** a whole disaster's 10,000 buildings are scored in ~7-13 s on a
  laptop GPU, and a single building takes 12-18 ms on the CPU. Speed is not a practical obstacle;
  accuracy on unseen disasters is.
- **Batch-1 GPU latency (~4.5-5.5 ms) doesn't separate the models.** At that size the time mostly goes
  to launching GPU work, not computing. One run gave 7.26 ms for post_only only because it was measured
  first, before the GPU had warmed up. Use batch throughput or CPU latency to compare models.
- All models fit easily in 4 GB at batch 64 (peak < 0.9 GB reserved by PyTorch).
- The earlier siamese 10-epoch run (2,208 s, Section 7) was slowed by the machine. Its first epochs
  took ~134 s, consistent with the clean 130 s here. Possible causes: battery power or other load;
  we didn't record the power state at that time.
- Not measured here: the classical baselines. Their whole run (feature extraction + 3 models + scoring)
  took ~2 minutes on CPU (Section 3), not broken down per model.

## 15. Robustness of the trained models (stage 2)

Code: `xbd_damage.robustness`. Nothing is retrained here. We take the trained checkpoints and re-score
the held-out disaster after changing the **post** image only. The pre image is an archive image the
responders already have, so the post image is the one that realistically shows up noisy, hazy or badly
compressed. All models see the exact same corrupted images (the random parts are seeded per corruption
and severity), so the comparison between models is paired.

Corruptions, 5 severities each (on the 64 px crop, pixel range 0..1):

| corruption | severity 1 .. 5 |
|---|---|
| Gaussian noise | sigma 0.02, 0.04, 0.08, 0.12, 0.18 |
| blur | Gaussian sigma 0.5, 1, 1.5, 2, 3 px |
| JPEG | quality 80, 50, 30, 15, 8 |
| brightness | +0.05, +0.1, +0.2, +0.3, +0.4 |
| contrast loss | contrast x0.8, 0.65, 0.5, 0.35, 0.2 |
| haze | 10% to 50% blend with a bright layer |
| pre/post misalignment | post shifted 1, 2, 4, 6, 8 px |
| cloud occlusion | bright square over 5% to 45% of the crop |

We also tried **colour matching** (histogram-match each post crop to its own pre crop, per channel).
This tests the idea from the progress report that some false alarms come from lighting or sensor colour
differences between the two dates. Finally we ran **adversarial attacks** on a fixed subset of 2,000 test
buildings: FGSM and PGD-10 (L-inf, eps 0.5 to 8 /255, random start for PGD) and a targeted PGD that
tries to push every damaged building to "no-damage".

"False alarm" below = share of truly undamaged buildings predicted as any damage class. "Missed damage"
= share of truly damaged buildings predicted as no-damage. Results are for the seed-0 checkpoints (Section 22 repeats everything over 3 seeds and corrects one claim)
(the ones from the progress report). Files: `reports/results/robustness_{michael,fires}.{md,json}` and
`reports/figures/robustness_{michael,fires}_{corruptions,error_types,adversarial,examples}.png`.

### Corruptions

| held out | model | clean macro-F1 | mean relative drop over all 40 settings | worst corruption (drop averaged over severities) |
|---|---|---|---|---|
| michael | post_only | 0.380 | 28.9% | Gaussian noise (69.4%) |
| michael | early | 0.362 | 21.3% | Gaussian noise (57.8%) |
| michael | siamese | 0.358 | **19.8%** | Gaussian noise (42.9%) |
| fires | post_only | 0.339 | 12.9% | Gaussian noise (54.8%) |
| fires | early | 0.349 | 17.2% | Gaussian noise (39.9%) |
| fires | siamese | **0.403** | 17.5% | Gaussian noise (42.8%) |

What we see:

- **Noise is by far the worst thing for every model.** At the two highest noise levels post_only on the
  fires drops to almost 0 macro-F1, because it starts calling everything one class. The siamese model
  degrades the most gracefully under noise on both settings.
- **On michael the siamese model is the most robust overall** (19.8% mean drop vs 28.9% for post_only).
  Our guess is that comparing two images gives it a reference, so a change that hits the whole post
  image is partly "explained" by the pre image instead of being read as damage.
- **On the fires the picture is less clean.** post_only has the smallest mean drop, but only because
  brightness and haze actually *raise* its score a bit (0.339 to 0.405 at brightness +0.2). Burned areas
  are dark, so brightening the image seems to push some false "destroyed" calls back to no-damage. We
  don't want to oversell this, it is one seed and it only happens on the fires.
- **siamese barely cares about misalignment** (flat line up to 8 px on both settings) even though it
  compares two images. The shared encoder plus global pooling makes it fairly shift tolerant. early
  fusion, which stacks the two images pixel by pixel, loses a bit more at 6 to 8 px, which is what you
  would expect.
- Cloud occlusion hurts everyone steadily, roughly in line with how much of the building gets covered.

### Colour matching (the lighting hypothesis)

| held out | model | macro-F1 clean / colour-matched | false alarms clean / matched | missed damage clean / matched |
|---|---|---|---|---|
| michael | post_only | 0.380 / 0.276 | 0.241 / 0.364 | 0.569 / 0.582 |
| michael | early | 0.362 / 0.298 | 0.211 / 0.093 | 0.569 / 0.790 |
| michael | siamese | 0.358 / 0.294 | 0.152 / 0.157 | 0.666 / 0.746 |
| fires | post_only | 0.339 / 0.288 | 0.337 / 0.341 | 0.205 / 0.227 |
| fires | early | 0.349 / 0.305 | 0.259 / 0.191 | 0.240 / 0.251 |
| fires | siamese | 0.403 / 0.374 | 0.248 / 0.188 | 0.073 / 0.207 |

So the hypothesis is **only half right**. For the two models that use the pre image, matching the
colours does cut false alarms (early on michael 0.211 to 0.093, siamese on fires 0.248 to 0.188), so
part of the false alarms really are colour differences. But matching the histograms also erases real
damage signal (burn scars, debris, flood water are colour changes too), so missed damage goes up and
macro-F1 goes down for every model. Plain histogram matching is too blunt to use as a fix. A better
version would match colours only on the background around the building, or learn it (colour jitter
during training), which we leave as future work.

### Adversarial attacks

| held out | model | clean (2,000 subset) | FGSM 1/255 | PGD 1/255 | PGD 4/255 | damage hidden by targeted PGD at 2/255 |
|---|---|---|---|---|---|---|
| michael | post_only | 0.373 | 0.024 | 0.000 | 0.000 | 100% |
| michael | early | 0.357 | 0.073 | 0.030 | 0.000 | 100% |
| michael | siamese | 0.361 | 0.081 | 0.015 | 0.000 | 100% |
| fires | post_only | 0.333 | 0.024 | 0.002 | 0.000 | 100% |
| fires | early | 0.347 | 0.069 | 0.019 | 0.000 | 98.3% |
| fires | siamese | 0.398 | 0.088 | 0.003 | 0.000 | 97.8% |

None of the models are adversarially robust, which is normal for networks trained without any defence.
A change of 1/255 per pixel (invisible to a person) is enough to wipe out the score, and a targeted
attack at 2/255 makes basically every damaged building in the subset look undamaged. FGSM is sometimes
weaker at 4/255 than at 1/255; that is a known quirk of one-step attacks, PGD is the number to trust.

Why we think this matters for the report: if damage maps feed aid allocation, someone who controls or
tampers with the post imagery could hide damage in a specific area and nobody looking at the images would
notice. That is a real argument for keeping a human in the loop and for checking imagery provenance,
and it goes in the ethics part of the report. It is not a practical threat model for our class project
(the attacker needs our weights), so we did not try adversarial training.

## 16. Three seeds per model, seed ensembles and calibration (stage 2)

Everything in the progress report was one seed. We retrained post_only, early and siamese with seeds
0, 1 and 2 on both settings (same settings as before: 10 epochs, 128 px, batch 64, sqrt weights).
Machine: RTX 3060 Laptop (6 GB), two trainings at a time, so the times in the queue logs are not
comparable with the 3050 Ti times in Section 14. Code: `xbd_damage.aggregate`, outputs
`reports/results/seeds_{michael,fires}.{md,json}` and `reports/figures/seeds_{michael,fires}_*.png`.

"Ensemble" = average of the 3 seeds' softmax outputs. The confidence intervals are the tile-level
paired bootstrap (1,000 resamples of test tiles) on the ensembles, and we also list the per-seed
differences so you can see if every seed agrees.

**hurricane-michael held out (10,000 buildings)**

| model | test macro-F1 (mean ± sd, 3 seeds) | ensemble macro-F1 | damage-F1 | F1 no / minor / major / destroyed |
|---|---|---|---|---|
| majority class | 0.197 | - | 0.000 | 0.790 / 0 / 0 / 0 |
| GBDT on change features | 0.277 | - | 0.165 | 0.622 / 0.253 / 0.084 / 0.148 |
| post_only | 0.362 ± 0.017 | 0.363 | 0.231 ± 0.056 | 0.749 / 0.231 / 0.130 / 0.336 |
| early | **0.373 ± 0.015** | **0.387** | 0.256 ± 0.037 | 0.749 / 0.294 / 0.135 / 0.316 |
| siamese | 0.359 ± 0.011 | 0.365 | 0.219 ± 0.053 | 0.766 / 0.234 / 0.111 / 0.325 |

**santa-rosa + socal fires held out (20,000 buildings)**

| model | test macro-F1 (mean ± sd) | ensemble macro-F1 | damage-F1 | F1 no / minor / major / destroyed |
|---|---|---|---|---|
| majority class | 0.220 | - | 0.000 | 0.881 / 0 / 0 / 0 |
| GBDT on change features | 0.356 | - | 0.033 | 0.840 / 0.014 / 0.021 / 0.548 |
| post_only | 0.359 ± 0.023 | 0.371 | 0.042 ± 0.004 | 0.768 / 0.023 / 0.021 / 0.625 |
| early | 0.371 ± 0.019 | 0.382 | 0.038 ± 0.008 | 0.849 / 0.015 / 0.027 / 0.592 |
| siamese | **0.407 ± 0.006** | **0.421** | 0.048 ± 0.004 | 0.839 / 0.023 / 0.027 / 0.740 |

Paired differences (ensembles, 95% bootstrap CI over tiles):

| setting | difference | macro-F1 | per-seed differences |
|---|---|---|---|
| michael | early - post_only | +0.024 [+0.008, +0.041] | -0.018, +0.023, +0.030 |
| michael | siamese - post_only | +0.002 [-0.014, +0.018] | -0.022, +0.004, +0.011 |
| michael | siamese - early | -0.022 [-0.039, -0.005] | -0.004, -0.019, -0.020 |
| fires | early - post_only | +0.011 [-0.003, +0.024] | +0.009, +0.028, -0.004 |
| fires | siamese - post_only | **+0.050 [+0.039, +0.060]** | +0.064, +0.060, +0.020 |
| fires | siamese - early | +0.038 [+0.029, +0.049] | +0.055, +0.031, +0.024 |

What changed compared to the progress report:

- **The seed-to-seed spread (sd 0.01 to 0.02 macro-F1) is as big as most of the gaps we were
  discussing.** In the progress report post_only looked best on michael (one seed). With three seeds
  it is the other way around: early is the best on michael, and siamese is basically tied with
  post_only. Honestly this was the most useful thing we learned overnight, because it means any
  single-seed difference under ~0.03 should not be trusted.
- **On the fires the siamese model is clearly better**, every seed agrees and the interval is far from
  0 (+0.050). It also has by far the smallest spread (sd 0.006) and the best destroyed-class F1 (0.740).
  So the answer to "does the pre image help" is: yes on the fires, and only through early fusion on
  michael, where the gain is smaller.
- **Ensembling 3 seeds adds about +0.01 macro-F1** for free on both settings (early on michael 0.373
  to 0.387, siamese on fires 0.407 to 0.421).
- minor and major damage are still close to useless on the fires (F1 around 0.02). The fires in xBD
  are mostly all-or-nothing (a house burns down or it doesn't), so there are very few minor/major
  examples to test on and the model rarely predicts them. damage-F1, which is a harmonic mean, gets
  dragged to ~0.04 by those two classes even though destroyed is found well. That is why we report
  macro-F1 as the main number and show per-class F1 next to it.

### Calibration (are the probabilities trustworthy?)

| setting | model (ensemble) | ECE | NLL | Brier | mean confidence | accuracy |
|---|---|---|---|---|---|---|
| michael | post_only | 0.173 | 1.136 | 0.565 | 0.78 | 0.61 |
| michael | early | 0.133 | 1.003 | 0.536 | 0.75 | 0.62 |
| michael | siamese | 0.178 | 1.170 | 0.556 | 0.80 | 0.62 |
| fires | post_only | 0.028 | 0.919 | 0.476 | 0.67 | 0.64 |
| fires | early | 0.052 | 0.751 | 0.359 | 0.71 | 0.75 |
| fires | siamese | 0.032 | 0.687 | 0.348 | 0.73 | 0.75 |

On the fires the probabilities are well calibrated (ECE about 0.03). On michael every model is
**overconfident**: it says ~80% on average but is right ~62% of the time. The worrying part is that
you only see this once you have the labels. On a real new disaster you'd have no idea which of the
two situations you're in, so the raw softmax should not be shown to responders as a "confidence".
We did not try temperature scaling. Our guess is it wouldn't help much here, because it would be fit
on the validation split, which comes from the training disasters where the model does much better
(val macro-F1 ~0.78 vs ~0.36 test on michael).

### Deferring uncertain buildings to a person (risk-coverage)

If the model only answers for the buildings it is most confident about and sends the rest to a human:

| setting | model | accuracy at 100% / 80% / 50% coverage | damaged share among deferred (at 50%) |
|---|---|---|---|
| michael | early | 0.615 / 0.665 / 0.754 | 0.46 (vs 0.35 overall) |
| michael | siamese | 0.621 / 0.684 / 0.770 | 0.46 |
| fires | siamese | 0.754 / 0.836 / 0.938 | 0.22 (vs 0.21 overall) |

On the fires, letting the model handle the 50% it is most sure about gives 94% accuracy. On michael
the gain is smaller, but the buildings it defers are more often damaged than average, which is the
right direction for a human-in-the-loop setup (the hard, damaged cases go to a person). Figures:
`reports/figures/seeds_{michael,fires}_risk_coverage.png` and `_reliability.png`.

## 17. Multimodal extension: GHSL population density (runs A to D of `MULTIMODAL_PLAN.md`)

### Data and features

- **Layer:** GHS-POP R2015A, epoch 2015, 250 m grid, World Mollweide (ESRI:54009), from the JRC
  open data site (`data/ghsl/`, not committed, about 1 GB). Global, so it covers all 10 disasters.
- **Time rule check:** the GeoTIFF inside the zip is dated 2016-08-30 and the release folder
  2016-10-28. Every disaster in our data happened after that, except hurricane-matthew (Oct 2016),
  where it is unclear if the data was public yet. We handle that with a masked-matthew run (below).
- **Linking buildings:** we added the building centroid (mean of the footprint's lon/lat vertices,
  from the `lng_lat` polygons in the labels) and some image metadata to `data/index.csv`, then
  reprojected the centroids to Mollweide and read the raster there.
- **Features (4 per building):** `log1p` population of the 250 m cell, `log1p` of the 3x3 (~750 m)
  and 5x5 (~1.25 km) window sums, plus a missing flag. Standardised with training-set mean and sd
  only. Variant "rank": each feature replaced by its percentile inside its own disaster, which removes
  the "which region is this" information. Code: `xbd_damage.ghsl` (`features` and `report`), output
  `data/context_ghsl.csv` keyed by building uid. No building had missing population.

### EDA: does density say anything about damage?

| disaster | median people in 3x3 window | Spearman(density, damage level) |
|---|---|---|
| guatemala-volcano | 117 | +0.271 |
| hurricane-florence | 78 | -0.311 |
| hurricane-harvey | 1,113 | -0.136 |
| hurricane-matthew | 1,998 | -0.138 |
| hurricane-michael | 492 | -0.046 |
| mexico-earthquake | 5,563 | -0.005 |
| midwest-flooding | 565 | -0.236 |
| palu-tsunami | 2,457 | -0.162 |
| santa-rosa-wildfire | 913 | -0.344 |
| socal-fire | 194 | -0.375 |

Inside most disasters, buildings in **less** dense areas are more damaged (strongest for the two
fires, which makes sense: the houses at the edge of town near the vegetation burn). But the sign
flips for the volcano, and the density levels themselves are very different between disasters
(median 78 vs 5,563). So the relationship is real but not the same everywhere, which is exactly the
setup where a model can learn something that doesn't transfer. Figures: `reports/figures/ghsl_population_eda.png`,
`ghsl_map_hurricane-michael.png`, `ghsl_map_santa-rosa-wildfire.png`.

### Run C: population only (no images)

Gradient boosting on the 4 features, same held-out split (`reports/results/ghsl_context.md`):

| held out | features | macro-F1 | majority class for reference |
|---|---|---|---|
| michael | raw log | 0.220 | 0.197 |
| michael | rank within disaster | 0.249 | 0.197 |
| fires | raw log | 0.196 | 0.220 |
| fires | rank within disaster | 0.211 | 0.220 |

Population alone is barely better than always guessing no-damage, and on the fires it is a bit worse.
So there is no strong shortcut here, but also not much signal.

### Run B vs run A: siamese with and without population (3 seeds each)

Late fusion as planned: the 4 features go through a small MLP (4 to 32 to 32), get concatenated with
the siamese image embedding, then a new head (256, ReLU, dropout 0.3, 4 classes). Modality dropout
0.3 during training (the context vector is zeroed and the missing flag set for 30% of samples).
Everything else identical to the image-only siamese.

| held out | A: siamese (images) | B: siamese + population | B - A (ensembles, 95% CI) | per-seed B - A |
|---|---|---|---|---|
| michael | 0.359 ± 0.011 | 0.370 ± 0.009 | +0.009 [-0.002, +0.019] | +0.003, +0.023, +0.007 |
| fires | **0.407 ± 0.006** | 0.384 ± 0.020 | **-0.020 [-0.024, -0.015]** | -0.024, -0.047, +0.002 |

### Run D: does model B actually use the population input?

We re-scored each B model with the context removed (zeroed + missing flag) or shuffled between
buildings (`python -m xbd_damage.fusion check`, results in `runs/<run>/context_check.json`):

| held out | seed | normal | context missing | context shuffled | predictions that change |
|---|---|---|---|---|---|
| michael | 0 | 0.361 | 0.365 | 0.359 | 1.3% / 0.8% |
| michael | 1 | 0.371 | 0.369 | 0.368 | 1.0% / 1.2% |
| michael | 2 | 0.378 | 0.382 | 0.378 | 2.5% / 1.4% |
| fires | 0 | 0.379 | 0.376 | 0.377 | 2.7% / 2.9% |
| fires | 1 | 0.367 | 0.367 | 0.364 | 3.1% / 3.7% |
| fires | 2 | 0.407 | 0.405 | 0.404 | 2.6% / 3.3% |

Taking the population away changes only 1 to 4% of the predictions and doesn't lower the score.
So the network learned to mostly ignore it, which matches run C (there just isn't much signal in it).

### Extra checks

- **Rank features (shortcut check), seed 0:** michael 0.397, fires 0.395. The michael number is the
  best single michael run we have, but removing the context at test time gives 0.396, so the gain does
  not come from the population input at test time. Most likely it is seed luck (the spread is about
  0.01 to 0.02). We only have seed 0 for this variant, so we don't draw any conclusion from it.
- **Time rule (hurricane-matthew masked as missing), seed 0:** 0.372 vs 0.361 for the same seed
  without the mask. So matthew's possibly-too-recent population data is not what drives anything.
- **Robustness:** population does not make the model more robust. With image corruptions the mean
  drop is 21.0% (B) vs 19.8% (A) on michael and 13.8% vs 17.5% on the fires, and adversarial results
  are the same (`reports/results/robustness_{michael,fires}_ctx.md`). We had hoped the model would lean
  on the population when the image gets bad, but it doesn't, which fits run D.
- **Calibration:** B is a bit worse on the fires (NLL 0.819 vs 0.687).

### Conclusion for the multimodal part

Our success criterion in the plan was "B beats A across seeds with a bootstrap interval excluding 0,
and D shows a drop". **It is not met.** On michael B is slightly ahead on all three seeds, but the
interval includes 0 and D shows the model isn't using the input. On the fires B is worse. We think the
main reasons are:

1. 250 m cells are much bigger than a building, so neighbouring houses with very different damage get
   the exact same values.
2. The density-damage relationship changes sign and scale between disasters, so what is learned on
   the training disasters doesn't carry over.
3. The image already shows a lot of what density would tell you (how built-up the area around the
   building is, in the 1.5x context crop).

We still think this is a useful negative result. It shows the time rule and the leakage checks
working, and it tells us the next modality should be something that is actually about the hazard
(wind speed, flood depth, fire perimeter, see Section 7 of the plan) rather than about where people
live. The GHS-POP R2023A 100 m check from the plan was not run.

## 18. Where do the models fail? (failure analysis on the seed ensembles)

Code: `xbd_damage.failure_analysis`. We joined the ensemble predictions with building size, how much
of the crop falls outside the image tile (edge padding) and the image metadata from the xBD labels
(off-nadir angle, days between the pre and post images). Accuracy intervals are tile-level bootstrap.
Full tables for all three models: `reports/results/failures_{michael,fires}.md`, figures
`reports/figures/failures_{michael,fires}.png`. Numbers below are for the siamese ensemble.

One caveat first: inside one test disaster the metadata only takes 2 or 3 values (one per satellite
pass), so these groups are also different places. We can't separate "the angle was bad" from "that
neighbourhood was different". Treat this as hints, not causes.

**Building size.** The smallest quarter of buildings is the hardest on the fires (accuracy 0.61 vs 0.82
for the largest quarter, false alarms 0.33 vs 0.15). A small house is only a few pixels in a 64 px crop
at this resolution. On michael size matters in a different way: the bigger the building, the more the
model **misses** damage (missed damage 0.43 for the smallest quarter vs 0.82 for the largest). Large
roofs with a few missing panels probably still look mostly intact from above.

**Crops at the tile edge.** About 17% of crops stick out of the 1024 px tile and get padded. On
michael that costs about 0.03 macro-F1 (0.369 fully inside vs 0.338 with 25% or more padding) and
missed damage goes up. On the fires there is no effect. A cheap fix would be to crop from
neighbouring tiles, or just shift the crop window inward.

**Pre/post acquisition mismatch.** On santa-rosa, the tiles whose pre image was taken 143 days before
the fire at 23 deg off-nadir have **0.44 false alarms**, against 0.23 for tiles with a pre image from
112 days before at 6 deg. A more oblique, older pre image makes the two images look more different
even where nothing happened, and the change-based model reads that as damage. This is the same
direction as the colour-matching result in Section 15. On michael the two pre acquisitions (20 deg /
318 days and 25 deg / 373 days) also have quite different results, but there the damage share is also
very different between the two groups (0.42 vs 0.20), so we can't say much.

**Post image off-nadir (fires).** The post image is 21 deg off-nadir for santa-rosa and 33 deg for
socal, and the score is 0.435 vs 0.352. But again, that is just santa-rosa vs socal.

## 19. Test-time batch-norm adaptation (AdaBN)

**Idea.** Every new disaster comes with its own image statistics: a different satellite pass,
different light, different landscape and roof types. The batch-norm layers still hold the means and
variances of the training disasters. AdaBN (Benson & Ecker, 2020, the idea we listed in the progress
report) just re-estimates those means and variances on the new disaster's own images. No labels, no
gradient steps, just one pass over the new images, so a responder could really do this on the day the
post images come in. Code in `src/xbd_damage/tta.py`, applied to all 18 seed models.

**Results (3 seeds, ensemble differences with tile-level bootstrap CIs).**

| setting | model | before | after AdaBN | ensemble diff [95% CI] |
|---|---|---|---|---|
| michael | post_only | 0.362 ± 0.017 | 0.355 ± 0.017 | -0.006 [-0.021, +0.009] |
| michael | early | 0.373 ± 0.015 | 0.343 ± 0.014 | -0.041 [-0.059, -0.026] |
| michael | siamese | 0.359 ± 0.011 | 0.341 ± 0.014 | -0.025 [-0.038, -0.011] |
| fires | post_only | 0.359 ± 0.023 | 0.339 ± 0.009 | -0.023 [-0.034, -0.013] |
| fires | early | 0.371 ± 0.019 | 0.357 ± 0.010 | -0.012 [-0.024, -0.000] |
| fires | siamese | 0.407 ± 0.006 | **0.417 ± 0.003** | **+0.010 [+0.005, +0.016]** |

Only one of the six cases gets better: siamese on the fires, where all three seeds go up and the
ensemble reaches 0.431, our best fires number so far. Everywhere else it hurts, and on michael it
hurts a lot for early fusion.

**Why we think it goes this way.** AdaBN assumes the new disaster differs from training mostly in
low-level image statistics. On michael the damage mix itself is very different (lots of minor and
major damage), so the re-estimated statistics also soak up the shift in content, not just in
appearance, and the decision boundaries end up in the wrong place. Calibration also gets worse on
michael for all three models (ensemble ECE goes up). The siamese model may be the one that survives
it on the fires because it passes pre and post through the same branch, so a shift that hits both
images partly cancels out.

**What we take from it.** We would not recommend it as a fix, because a responder can't know in
advance whether the new event behaves like the fires or like michael. We report it as a tested idea
that helps in one narrow case. Tables in `reports/results/adabn_{michael,fires}.md`.

## 20. A second context modality: terrain and the hazard footprint

**Why.** The GHSL population layer (Section 17) did not help, and its link with damage was weak. So
we tried context that is closer to the physics of each hazard. All of it is public and available
before or right after the event, so it follows the same time rule as GHSL (nothing a responder would
not have on day one).

**Layers** (`src/xbd_damage/hazard.py`, output `data/context_hazard.csv`, 159,794 buildings):

- **Terrain** from the SRTM elevation tiles (AWS terrain tiles, 1 arc-second): elevation, elevation
  relative to the 1 km neighbourhood mean, and slope.
- **Hurricanes**: the IBTrACS best track, interpolated every 10 minutes. The feature is the signed
  distance from the building to the radius-of-maximum-wind swath (negative means inside).
- **Wildfires**: the NIFC fire perimeters for Tubbs and Nuns (santa-rosa) and Woolsey and Hill
  (socal). Signed distance to the perimeter edge, negative inside.
- Disasters without a footprint (earthquake, tsunami, volcano, the inland flood) get "not
  applicable", which the model sees as the training mean plus a flag.

The features use one hazard-agnostic format (distance to the footprint, inside or not), so one model
can use the hurricane and the fire layers together. An optional variant also adds hazard-type
one-hots.

**Does it carry signal?** Spearman correlation with the damage level:

| disaster | rho (hazard distance) | rho (elevation) |
|---|---|---|
| santa-rosa-wildfire | -0.714 | +0.447 |
| socal-fire | -0.481 | +0.179 |
| hurricane-matthew | -0.355 | +0.122 |
| hurricane-michael | -0.265 | +0.236 |
| hurricane-florence | +0.353 | -0.504 |
| hurricane-harvey | +0.128 | -0.059 |

This is much stronger than anything GHSL had. Closer to the fire edge or the hurricane's core means
more damage, which is what you would expect. The interesting part is that the sign flips for
florence and harvey. Those were flood events more than wind events, and there damage depends on being
low and near water rather than close to the storm centre (look at elevation for florence, -0.504). So
the useful context depends on the hazard type, which is why we also try the one-hot variant.

**Context alone is not enough.** A gradient-boosted tree on only these features gets 0.151 on
michael and 0.219 on the fires, at or below always guessing "no damage". So the features can rank
buildings inside a disaster but can't classify them on their own. Whether they add anything on top
of the images is what the fusion runs check (`siamese_hz_*` and `siamese_hztype_*`, 3 seeds per
setting, same late fusion and modality dropout as Section 17).

**Fusion results** (3 seeds each, `reports/results/hazard_fusion_{michael,fires}.md`, run log R23):

| held out | model | test macro-F1 (3 seeds) | ensemble | damage-F1 | accuracy | ECE (ens.) |
|---|---|---|---|---|---|---|
| michael | siamese (images only) | 0.359 ± 0.011 | 0.365 | 0.219 | 0.610 | 0.178 |
| michael | + population (Section 17) | 0.370 ± 0.009 | 0.374 | | | |
| michael | + terrain and hazard | **0.393 ± 0.021** | 0.394 | 0.303 | 0.589 | 0.177 |
| michael | + terrain, hazard and type one-hots | 0.382 ± 0.021 | **0.401** | 0.303 | 0.539 | 0.107 |
| fires | siamese (images only) | 0.407 ± 0.006 | 0.421 | 0.048 | 0.716 | 0.032 |
| fires | + population (Section 17) | 0.384 ± 0.020 | 0.401 | | | |
| fires | + terrain and hazard | **0.417 ± 0.006** | **0.430** | 0.055 | 0.768 | 0.094 |
| fires | + terrain, hazard and type one-hots | 0.396 ± 0.006 | 0.412 | 0.045 | 0.698 | 0.055 |

Paired tile bootstrap on the seed ensembles, fused minus images only:

| held out | context | macro-F1 [95% CI] | damage-F1 [95% CI] | accuracy [95% CI] | per seed |
|---|---|---|---|---|---|
| michael | terrain + hazard | +0.029 [+0.017, +0.039] | +0.069 [+0.043, +0.097] | -0.023 [-0.032, -0.014] | +0.012, +0.061, +0.027 |
| michael | + type one-hots | +0.035 [+0.023, +0.048] | +0.092 [+0.067, +0.119] | -0.061 [-0.075, -0.046] | +0.038, +0.009, +0.022 |
| fires | terrain + hazard | +0.009 [+0.003, +0.015] | +0.009 [-0.007, +0.022] | +0.045 [+0.034, +0.055] | +0.016, -0.005, +0.018 |
| fires | + type one-hots | -0.009 [-0.015, -0.003] | +0.001 [-0.011, +0.013] | -0.020 [-0.031, -0.009] | -0.001, -0.024, -0.009 |

So this time the second modality actually works. On michael it's the biggest gain we got from
anything in the project: +0.034 on the seed mean, every seed goes up, and the CI is well above 0.
It also beats our best images-only model there (early fusion, 0.373 ± 0.015). The gain sits exactly
where the image models were weakest: minor damage F1 goes from 0.234 to 0.302 and major damage from
0.111 to 0.181, while no-damage F1 drops a bit (0.766 to 0.743) and accuracy loses 2 points. In plain
words, knowing that a building sits inside the storm core makes the model more willing to call damage
that it can only half see in a 64 px crop. On the fires the gain is small (+0.009) but still above 0,
and accuracy goes up 4.5 points. The cost there is calibration: ECE goes from 0.032 to 0.094.

The hazard-type one-hots are not worth it. They hurt on the fires and on michael they give a higher
ensemble score but a lower seed mean and 6 points less accuracy. The check below shows why.

**Is the model really using the context, and which part?** Same idea as run D in Section 17, but now
we also switch off one feature group at a time by setting it to its training mean (`fusion check`,
`context_check.json` in each run). Mean over the 3 seeds, change in test macro-F1 and share of
predictions that change:

| model | all context missing | shuffled between buildings | without terrain | without hazard distance | without type one-hots |
|---|---|---|---|---|---|
| michael, terrain + hazard | -0.011 (9.0%) | -0.011 (6.0%) | -0.002 (1.5%) | -0.011 (8.2%) | |
| michael, + type | -0.002 (20.6%) | -0.004 (3.6%) | +0.001 (1.5%) | -0.003 (4.9%) | +0.010 (13.6%) |
| fires, terrain + hazard | -0.008 (6.0%) | -0.007 (7.1%) | -0.005 (4.7%) | -0.003 (5.3%) | |
| fires, + type | -0.011 (6.1%) | -0.008 (7.3%) | -0.006 (4.3%) | -0.003 (5.1%) | -0.002 (1.5%) |

For GHSL, taking the population away changed only 1 to 4% of predictions. Here it's 6 to 9%, so the
model does lean on the context. On michael almost all of it is the hazard distance: removing it costs
as much as removing everything, while terrain changes only 1.5% of predictions. On the fires both
groups matter about equally, which fits the correlation table (elevation has rho +0.447 at
santa-rosa). The type one-hots explain the michael result above: switching them off at test time
*raises* macro-F1 by 0.010 and changes 14% of the predictions. In training, "hurricane" covers
florence and harvey too, and those behaved like floods with the opposite sign. So the one-hot says
"hurricane" without saying which kind, and the model learns a mixed rule that doesn't fit michael.
The generic version without types is the one we keep.

**Where the rest of the gain comes from.** Taking the context away at test time costs only about
0.011 on michael, but the fused model is 0.034 above the images-only one. So only about a third of
the gain is the context being read at test time. The rest comes from training with it. Two possible
reasons: (1) the extra head and the modality dropout regularise the network by themselves, or (2)
having the hazard information during training lets the image branch learn cleaner features, because
it no longer has to explain damage it can't see from the pixels. The population model is a control
for (1), since it has the same head and dropout but a context with almost no signal. It got
0.370 ± 0.009 on michael, so roughly 0.011 of the gain is the architecture. Hazard against
population, same architecture, paired bootstrap on the ensembles: +0.020 [+0.008, +0.031] on michael
and +0.029 [+0.022, +0.035] on the fires, every seed positive in both
(`reports/results/hazard_vs_population_{michael,fires}.md`). On the fires the population model was
below the plain siamese, so there the architecture alone does not explain anything. Also, the hazard model with the
whole context removed still scores 0.382 on michael, above the population model *with* its context,
which points to (2), but we did not test it directly.

**Caveat on timing.** We used the IBTrACS best track and the final NIFC perimeters. Both are cleaned
up after the event. A responder on day one would have the operational track advisories and the first
mapped perimeter, which are less precise, so the context gains here are best read as an upper bound.

## 21. ImageNet pretraining vs training from scratch

Same siamese model and settings, seed 0, only `--no-pretrained` changed:

| setting | pretrained (val / test) | from scratch (val / test) |
|---|---|---|
| michael | 0.803 / 0.358 | 0.794 / **0.297** |
| fires | 0.734 / 0.403 | 0.703 / **0.380** |

On the validation tiles (seen disasters) the scratch model is almost as good. On the unseen disaster
it drops by 0.06 on michael and 0.02 on the fires. So the ImageNet features are not mainly helping
the model fit our data, they are helping it **transfer** to a disaster it has never seen. This also
backs up using a pretrained backbone everywhere else. It is one seed only, so read the fires gap
with some care (the seed spread for the pretrained model there is about 0.006).

## 22. Robustness again, now over three seeds

Section 15 used the seed-0 checkpoints only. We ran the same suite on seeds 1 and 2, so the tables in
`reports/results/robustness_{michael,fires}.md` are now means over 3 seeds:

| held out | model | clean macro-F1 | colour-matched | mean relative drop | worst corruption (drop) |
|---|---|---|---|---|---|
| michael | post_only | 0.362 ± 0.017 | 0.273 ± 0.005 | 27.3% | Gaussian noise (68.4%) |
| michael | early | 0.373 ± 0.015 | 0.315 ± 0.015 | 22.1% | Gaussian noise (43.2%) |
| michael | siamese | 0.359 ± 0.011 | 0.299 ± 0.009 | 21.6% | Gaussian noise (52.0%) |
| fires | post_only | 0.359 ± 0.023 | 0.310 ± 0.020 | 15.5% | Gaussian noise (60.4%) |
| fires | early | 0.371 ± 0.019 | 0.344 ± 0.035 | 16.5% | Gaussian noise (29.1%) |
| fires | siamese | 0.408 ± 0.006 | 0.385 ± 0.010 | 18.1% | Gaussian noise (47.0%) |

What holds up and what doesn't:

- **Holds:** on michael the two models that see the pre image lose clearly less than post_only (about
  22% vs 27%). On the fires post_only again has the smallest mean drop. Noise is still the worst
  corruption for everyone.
- **Doesn't hold:** in Section 15 we said siamese degrades the most gracefully under noise. With 3
  seeds that is wrong, **early fusion** is the most noise-robust on both settings (43% vs 52% drop on
  michael, 29% vs 47% on the fires). Overall, early and siamese are tied on michael (22.1% vs 21.6%).
  Good example of why we did not want to trust one seed.
- **Colour matching:** same story as before. It still cuts false alarms for the models that use the
  pre image (early on michael 0.220 to 0.126, siamese on the fires 0.264 to 0.213) and still lowers
  macro-F1 for all six models, because missed damage goes up.

## 23. How much do noisy labels hurt? (label-noise curve, 3 seeds)

xBD labels are known to be noisy, mostly between neighbouring levels (minor vs major is hard even for
annotators). We moved 10, 20 or 40% of the training and validation labels one damage level up or down
and trained the siamese model on michael, 3 seeds each. Test labels stay clean.

| labels moved | test macro-F1 (3 seeds) | ensemble | ensemble diff vs clean [95% CI] | val macro-F1 | ECE (ens.) |
|---|---|---|---|---|---|
| 0% | 0.359 ± 0.011 | 0.365 | | about 0.80 | 0.178 |
| 10% | 0.356 ± 0.038 | 0.363 | -0.002 [-0.014, +0.009] | 0.677 | 0.039 |
| 20% | 0.367 ± 0.025 | 0.387 | +0.022 [+0.009, +0.036] | 0.599 | 0.068 |
| 40% | 0.351 ± 0.019 | 0.370 | +0.005 [-0.013, +0.026] | 0.478 | 0.137 |

This surprised us. Even with 40% of the labels wrong by one level, the score on the unseen disaster
**does not go down**. The validation score falls a lot, but only because the validation labels are
noisy too. Our reading:

- The noise is only one level and goes both ways, so on average the model still learns where the
  boundaries are.
- On a new disaster the domain shift is the real bottleneck. A model that fits the seen disasters a
  bit less tightly loses nothing there (and at 20% it even does slightly better).
- Calibration gets **much** better (ECE 0.178 down to 0.039 at 10%). Noisy neighbouring labels work
  like label smoothing, so the model stops being so overconfident, and michael was exactly where our
  clean models were badly overconfident (Section 16).

It is not completely free: accuracy drops at 40% (-0.045 [-0.057, -0.034]) and the seed spread at
10% is large (± 0.038). But the practical message is useful: label quality between neighbouring levels
is not what holds us back on new disasters. It also suggests label smoothing as a cheap thing to try,
which we will screen with `--val-disasters`.

## 24. Leaving the floods out of training

Earlier we suspected the three flood events (harvey, florence, midwest-flooding) confuse the
"major damage" class, since flood damage looks nothing like wind damage from above. So we trained
without them (seed 0) and tested on michael again.

| model | macro-F1 | diff [95% CI] | F1 no / minor / major / destroyed |
|---|---|---|---|
| post_only | 0.380 | | 0.736 / 0.297 / 0.143 / 0.341 |
| post_only, no floods | 0.378 | -0.002 [-0.015, +0.012] | 0.766 / 0.273 / 0.174 / 0.299 |
| siamese | 0.358 | | 0.770 / 0.212 / 0.130 / 0.320 |
| siamese, no floods | 0.370 | +0.012 [-0.003, +0.027] | 0.772 / 0.188 / 0.193 / 0.328 |

Weak support. Major-damage F1 does go up for both models (+0.03 and +0.06), which fits the idea that
flood "major" labels teach the wrong look for wind damage. But minor damage gets worse, and the
overall change is within the noise. So throwing away a third of the training disasters is not a net
win. A better route is to tell the model which hazard it is looking at, which is what the hazard-type
one-hots in Section 20 do.

## 25. Random split vs held-out disaster (how optimistic is the usual setup?)

Most xBD papers split tiles at random, so the test tiles come from disasters the model has trained on.
We ran that setup with exactly the same code and settings (10% of tiles from all ten disasters as
test, seed 0):

| model | random split test macro-F1 | held-out michael | held-out fires (3-seed mean) |
|---|---|---|---|
| post_only | 0.750 | 0.380 | 0.359 |
| siamese | 0.755 | 0.358 | 0.407 |

The random split roughly **doubles** the score. So the numbers you usually see for xBD say much more
about interpolating within known disasters than about what a responder would get on the next event,
which is exactly why we test on held-out disasters. The second thing worth noticing: on the random
split the pre image adds almost nothing (+0.005), while on the held-out fires it adds +0.05 (Section
16). The benefit of the change-detection design only really shows when the model has to generalize.
The test sets are different, so there is no paired CI here, but a gap this size does not need one.

## 26. Learning curve: does more data from the same disasters help?

Siamese on michael, seed 0, keeping a nested share of the training tiles (val and test unchanged):

| training tiles | val macro-F1 (seen disasters) | test macro-F1 (michael) | train time |
|---|---|---|---|
| 10% | 0.744 | 0.344 | 8.7 min |
| 25% | 0.749 | 0.338 | 16 min |
| 50% | 0.789 | 0.362 | 25.7 min |
| 100% | 0.803 | 0.358 | about 42 min |

On the seen disasters more data keeps helping (0.74 to 0.80). On the unseen one the curve is flat:
full data vs 10% is +0.014 [-0.002, +0.030], and 50% is already as good as 100%. So with the disasters
we have, more of the same imagery does not close the cross-disaster gap. More **different**
disasters probably would, which the leave-one-disaster-out runs will help show. On the efficiency side,
training on 10% of the tiles takes a fifth of the time and costs only about 0.01 to 0.02 on the new
disaster. One seed per point, and the seed spread at full data is about 0.011.

## 27. Other backbones, and efficiency with energy on the RTX 3060

**Setup.** Siamese with four other ImageNet backbones (ResNet-34, ResNet-50, MobileNetV3-Large,
EfficientNet-B0), michael held out, seed 0, everything else as before (run log R24). Then all seven
architectures went through `xbd_damage.efficiency` in one process on this laptop: RTX 3060 Laptop
6 GB, on mains power, nothing else on the GPU (idle board power 12.8 W before starting). Same settings
as Section 14 (batch 64, 128 px input, mixed precision for training, fp32 for inference). New this
time: `nvidia-smi` samples the board power every 0.25 s during the training epoch and the test pass,
so we get energy as mean watts times seconds. That's the whole board including its idle draw, so the
differences between models are what matter. Section 14 was measured on the other laptop (RTX 3050
Ti), so don't mix numbers between the two tables. This was one pass, not two like Section 14.
Output: `reports/results/efficiency_laptop.{md,json}`, CIs in `reports/results/backbones_michael.md`.

| siamese backbone (or model) | test macro-F1 | vs siamese ResNet-18 [95% CI] | params (M) | GFLOPs / building | checkpoint (MB) | train s / epoch | train kJ / epoch | peak GPU MB, train | GPU ms, batch 1 | CPU ms, batch 1 | 10k test buildings (s) | J / 1000 buildings |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| post_only ResNet-18 | 0.380 | | 11.18 | 1.18 | 42.7 | 60.6 | 3.3 | 436 | 3.6 | 7.9 | 5.9 | 30 |
| early ResNet-18 | 0.362 | | 11.19 | 1.26 | 42.7 | 62.5 | 3.6 | 459 | 3.7 | 8.5 | 7.1 | 37 |
| ResNet-18 | 0.358 | | 11.57 | 2.37 | 44.2 | 85.9 | 5.5 | 695 | 3.8 | 15.2 | 7.9 | 48 |
| ResNet-34 | 0.372 | +0.015 [+0.002, +0.027] | 21.68 | 4.79 | 82.8 | 128.1 | 8.8 | 1040 | 6.5 | 27.7 | 11.1 | 72 |
| ResNet-50 | **0.392** | **+0.034 [+0.020, +0.049]** | 25.08 | 5.34 | 96.0 | 185.1 | 13.2 | 2140 | 9.0 | 32.7 | 16.4 | 115 |
| MobileNetV3-Large | 0.374 | +0.016 [+0.003, +0.028] | 3.71 | 0.29 | 14.3 | 106.5 | 6.1 | 997 | 9.1 | 14.1 | 7.4 | 44 |
| EfficientNet-B0 | 0.351 | -0.007 [-0.019, +0.005] | 4.99 | 0.51 | 19.3 | 143.1 | 9.1 | 1913 | 12.3 | 20.6 | 9.9 | 64 |

The test macro-F1 is the seed-0 run of each model (the 3-seed means for the first three are in
Section 16). The CIs are a tile bootstrap, so they cover which test tiles we happened to get, not the
seed. With a seed spread of about 0.011 for ResNet-18, only the ResNet-50 gap is big enough to take
seriously from one seed.

**What we take from it:**

- **A bigger backbone helps on the unseen disaster.** ResNet-50 gets 0.392, +0.034 over ResNet-18,
  with damage-F1 +0.056 [+0.032, +0.079] and no loss in accuracy. The gain is again in minor (0.212
  to 0.283) and major damage (0.130 to 0.170). The validation score does not see this at all: all
  five backbones sit between 0.79 and 0.81 on the seen disasters, and ResNet-34 even has the best one.
  So the in-distribution split could not have picked ResNet-50, which is the same lesson as Section 25.
  One seed only, so it needs 2 more before it goes in the report as a firm result.
- **What ResNet-50 costs.** 2.2x the training time per epoch, 2.4x the training energy, 3x the peak
  training memory (2.1 GB, still fits a 4 GB card), 2.4x the energy per building and 2.2x the CPU
  latency. In absolute terms that's still 16 s for a whole 10,000-building disaster on a laptop GPU
  and 115 J (0.03 Wh) per 1,000 buildings. A full 10-epoch training run is about 130 kJ, roughly
  0.04 kWh at the board, against 0.015 kWh for ResNet-18.
- **FLOPs are not speed.** MobileNetV3 has 8x fewer FLOPs and 3x fewer parameters than ResNet-18, but
  on this GPU it trains 24% slower, needs 43% more training memory, and has over twice the batch-1
  latency. On the CPU it's only 7% faster. Depthwise convolutions and lots of small layers don't keep
  a GPU busy, and at 128 px the memory goes to activations, not weights. EfficientNet-B0 is worse on
  every measured cost except size and is also the least accurate. Where MobileNetV3 does win is the
  file: 14 MB instead of 44 MB, which counts if the model has to be sent over a weak connection into
  a disaster area. Its macro-F1 is slightly higher than ResNet-18, but damage-F1 is lower because it
  almost gives up on major damage (F1 0.087).
- **The fusion design costs about what Section 14 said.** Siamese runs the encoder twice, so it has 2x
  the FLOPs of post_only, 1.4x the training time (1.5x on the 3050 Ti) and 1.6x the energy per
  building. Early fusion costs almost the same as post_only. The 3060 is about 1.5x faster than the
  3050 Ti for training (86 vs 130 s per siamese epoch).
- **The cheapest way to get +0.03 is the context, not a bigger network.** Adding the terrain and
  hazard context to siamese ResNet-18 (Section 20) gives 0.393 ± 0.021 over 3 seeds, about the same as
  ResNet-50, and the context MLP adds almost nothing to the cost. Doing both is the obvious candidate
  for the final model.

**Which model under which constraint** (all numbers above, michael held out):

| deployment situation | what limits it | pick | why |
|---|---|---|---|
| laptop or cloud GPU, whole disaster at once | nothing really, 10k buildings take 6 to 16 s | siamese ResNet-50, plus context if the combination holds up | most accurate, cost doesn't matter here |
| CPU only, no GPU at the field office | latency, 8 to 33 ms per building | siamese ResNet-18 + context | 10k buildings in about 2.5 min one at a time on the laptop CPU; ResNet-50 needs about 5.5 min, still fine |
| model must be downloaded over a bad link | file size | MobileNetV3 siamese (14 MB) | 3x smaller than ResNet-18 at similar macro-F1, but weak on major damage |
| small GPU (4 GB) for retraining on a new disaster | training memory | anything here | the largest (ResNet-50) peaks at 2.4 GB reserved |
| cheapest possible | energy, CPU time | post_only ResNet-18 | half the cost of siamese, fine on michael, but -0.05 on the fires (Section 16) |

In short, for this task the compute is small next to the cost of getting the imagery in the first
place. What actually decides the choice is accuracy and robustness on a new disaster, plus file size
if the model has to be shipped. On data size against gain, see the learning curve (Section 26):
going from 10% to 100% of the training tiles adds only about 0.014 on a new disaster.

## 28. Telling the model which building to judge (footprint mask channel)

**The problem.** Every crop is a square 1.5x the building's size, with a 32 px minimum, centred on the
building. The model is never told which building in the crop is the one being labelled; it has to
assume "the thing in the middle". For a small house in a dense neighbourhood the 32 px minimum window
can hold several houses, some damaged and some not. Section 18 already showed that small buildings
are where the errors pile up.

**The change.** `crops.py --mask` rasterises the building's own polygon (from the label JSON next to
the images, so the index does not have to be rebuilt) into the same window as the image crop, and
`train.py --mask` gives it to the network as a 4th channel next to RGB, for the pre and the post crop
(early fusion gets 8 channels). Details:

- The mask is drawn at 4x the crop size and averaged down, so a 20 px house keeps its shape and the
  border pixels get partial values. Pixel j of the tile is taken to span [j, j+1), the same convention
  as the bbox of the crop window, so mask and image line up pixel for pixel (tested in
  `tests/test_footprint.py`).
- One mask is used for both images: xBD gives one polygon per building and the pre/post tiles are aligned.
- The mask goes through the same flips and rotations as the images, and is not normalised (0 to 1).
- The first-layer filters for the mask channel start at **zero**. At step 0 the network is exactly the
  ImageNet ResNet-18, so any difference after training comes from the network learning to use the mask.
  The RGB filters are copied as before.
- The same command also records how crowded each crop is: `n_other` (other buildings with at least
  part of their footprint inside the window, un-classified ones included), `other_frac` (share of the
  crop covered by them) and `target_frac` (share covered by the building itself).

**128 px crops.** The new shards are built at 128 px instead of 64 px. This is a side change, not the
main one. The models already resize every crop to 128 px before the CNN (`--upsample 128`), so the
compute is the same; storing 128 px just removes one 64 -> 128 resize. It only adds real detail for
the larger buildings: the median building is about 900 px², so its crop window is about 45 to 50 tile
pixels and the 64 px crop was already an enlargement for roughly three quarters of the buildings. The
limit on detail is the satellite resolution, not the crop size. To keep the two changes apart, the
queue also trains a 128 px model without the mask.

**Runs (queue `mask`).** Siamese, both settings, 3 seeds, same training settings as every other run:

| group | crops | mask | runs |
|---|---|---|---|
| reference | 64 px | no | `siamese_{michael,fires}_s{0,1,2}` (already done, R11) |
| crop128 | 128 px | no | `siamese_c128_{michael,fires}_s{0,1,2}` |
| mask128 | 128 px | yes | `siamese_mask128_{michael,fires}_s{0,1,2}` |

The shards use the same `--max-per-disaster 10000 --seed 0` sample, so all three groups are tested on
the same 10,000 michael / 20,000 fire buildings; the analysis matches them on (tile_id, uid) anyway.

**Analysis.** `python -m xbd_damage.footprint_analysis` scores the groups on the same buildings, split
by building size (area quartiles), by crowding (0 / 1-2 / 3-5 / 6+ other buildings in the crop), and by
size x crowding (small = Q1-Q2, crowded = at least the median number of neighbours). For each bin:
macro-F1 mean ± sd over seeds and of the seed ensemble, F1 for minor and major damage, and for each
group against the reference the ensemble delta with a 95% paired tile bootstrap CI and in how many
seeds it wins. What would support the idea: a positive overall delta that is **largest for small,
crowded buildings** and close to zero for large, isolated ones. If the gain were the same everywhere,
it would more likely come from the 128 px crops than from the mask (compare crop128 with mask128).

Size and crowding are not independent: because of the 32 px minimum, small buildings get a relatively
larger window and so more neighbours. The script prints the rank correlation, and the size x crowding
table is the one to quote when separating the two.

```powershell
python -m xbd_damage.crops --index data\index.csv --out data\crops128 --size 128 --mask
powershell -ExecutionPolicy Bypass -File scripts\run_queue.ps1 -Set mask
foreach ($k in "michael", "fires") {
  python -m xbd_damage.footprint_analysis --shards data\crops128 --name $k `
      --group base64="runs/siamese_${k}_s?" crop128="runs/siamese_c128_${k}_s?" mask128="runs/siamese_mask128_${k}_s?" `
      --out reports/results/footprint_$k
  python -m xbd_damage.aggregate --name mask_$k --group siamese=runs/siamese_${k}_s? `
      crop128=runs/siamese_c128_${k}_s? mask128=runs/siamese_mask128_${k}_s? `
      --pairs siamese:mask128 siamese:crop128 crop128:mask128 --out reports/results/seeds_mask_$k
}
```

Outputs: `reports/results/footprint_{michael,fires}.{md,json}` and `reports/figures/footprint_*.png`
(top: macro-F1 per bin for each group, bottom: delta against the reference with its CI).

**Practical notes.**
- Memory: 128 px shards are 4x larger. All 85,273 buildings at 128 px are about 8.4 GB of images plus
  1.4 GB of masks in RAM. `load_shards` now fills one preallocated array instead of concatenating
  (which held everything twice) and the datasets index into it instead of copying their split, so
  peak use is about the final size. With 16 GB of RAM this should fit; if it does not, build the
  shards with `--size 96` instead (about 5.5 GB) and say so in the report.
- Building the 128 px mask shards takes a few minutes longer than the 64 px ones (the masks and
  neighbour counts cost about 6 ms per building).
- `robustness`, `tta`, `gradcam`, `pre_ablation` and `major_analysis` feed 3-channel images and do not
  support mask runs yet; the sweeps (`robustness run`, `tta`) skip them, and also skip runs whose crop
  size differs from the `--shards` folder given, so the old 64 px workflow is unchanged.
  `evaluate`, `aggregate`, `failure_analysis` and `footprint_analysis` only read predictions and work for
  every run (give `evaluate` the 128 px shards for the error gallery of the new runs).
- Results: none yet. Fill in from `reports/results/footprint_*.md` when the queue has finished.

**Running it on Colab** (`notebooks/colab_mask.ipynb`, `scripts/run_queue.sh`).

- *Memory:* Colab has about 12.7 GB of RAM and training holds every crop in memory, so the 128 px shards
  (9.8 GB with masks, plus 2 to 3 GB for PyTorch) do not fit. Building the crops in chunks does not
  change this: `crops.py` already writes one shard per disaster, so building is cheap; the limit is
  training, which needs all of them at once. On Colab we use **96 px** crops: 4.7 GB of images + 0.8 GB
  of masks. This loses almost nothing, because every crop is resized to 128 px before the CNN anyway and
  96 vs 128 only differs for buildings wider than 64 px (on michael 75% are under about 37 px wide). The
  run names carry the size (`siamese_mask96_*`, `siamese_c96_*`), so 96 and 128 runs never mix.
- *Where things live:* the 96 px shards are built on the laptop (`--size 96 --mask`) and uploaded to
  Drive; each session copies them to Colab's local disk. Checkpoints and results are written straight
  to Drive. The 6 reference runs only need `results.json` and `test_predictions.npz` on Drive.
- *Disconnects:* the queue starts every run with `train.py --resume`, which saves `last.pt` (model,
  optimiser, scheduler, AMP scaler, RNG states) after every epoch and continues from it, so a disconnect
  costs at most one epoch. `last.pt` is deleted once `results.json` is written. Finished runs are skipped.
- *Time:* on the RTX 3060 a siamese epoch at 128 px takes 86 s (Section 27), so a run alone is about
  15 to 20 min. A Colab T4 should be somewhat slower; expect roughly 20 to 35 min per run including
  loading and testing. The first run (michael, mask, seed 0) measures it. One seed per session = 4 runs
  = about 1.5 to 2.5 h, so the 12 runs take three sessions; `--max-hours` stops the queue from starting
  a run late in a session.
- *What to compare:* the new runs are trained on a different GPU with 2 loader workers (the laptop runs
  used 0), which only changes the order of the random augmentations. The cleanest test of the mask is
  therefore **c96 vs mask96**: same crops, same machine, the mask is the only difference. base64 vs c96
  shows the effect of the crop size.

## 29. Validating on a held-out disaster (hurricane-matthew)

**Fixed on 5 Dec 2026, before any run with this setup existed.** The validation disaster will not be
changed later, whatever the test results show.

**Why.** Until now the epoch (and every setting) was chosen on 10% random *tiles* of the training
disasters. Those tiles come from disasters the model trains on, so every model scores about 0.80 there
and 0.35-0.40 on the unseen test disaster, and the tile score does not rank models the way the test
does. On michael (3 seeds, reports/results/seeds_michael.md) the tiles rank siamese (0.779) > early
(0.777) > post_only (0.762), the test ranks early (0.373) > post_only (0.362) > siamese (0.359). The
validation should behave like the test: a whole disaster the model has never seen.

**Why matthew.** Class counts in our 10,000-per-disaster sample (no / minor / major / destroyed):

| disaster | no | minor | major | destroyed | usable as validation? |
|---|---|---|---|---|---|
| hurricane-matthew | 1932 | 4950 | 1461 | 1657 | yes: every class in the thousands |
| hurricane-harvey | 5002 | 1203 | 3623 | 172 | destroyed too thin for a stable macro-F1 |
| hurricane-florence | 4689 | 132 | 1245 | 54 | minor and destroyed missing |
| midwest-flooding, mexico-earthquake, palu-tsunami, guatemala-volcano | | | | | almost no minor and/or major |
| hurricane-michael, santa-rosa-wildfire, socal-fire | | | | | test disasters |

The cost: matthew holds about 75% of the minor-damage buildings the michael model trains on (4,950 of
~6,600), so holding it out lowers michael's test score. Therefore: **every decision is made on
matthew, then the final model is retrained once on all training disasters, matthew included**, for
the number of epochs matthew chose (median over seeds), with `train.py --select-last`.

**Rules (enforced in code).**
1. matthew is never trained on: `make_datasets` asserts that no building of a validation or test
   disaster is in the training split, and that no tile is in two splits. `results.json` records the
   disasters and class counts of every split (`split_info`).
2. Everything computed from the data uses the training split only: the class weights
   (`train.py`, from `ds["train"].y`) and the scaling of the hazard / terrain / population features
   (`make_datasets`, training buildings only). With matthew and michael both out of training, the
   "wind hurricane" disaster-type feature never varies in training and is switched off automatically.
3. Nothing is chosen on michael or the fires: the test set is scored once, at the end of a run.

**The old tile validation as a recorded second opinion.** `--diag-tile-val` keeps the usual 10% val
tiles out of training (so the training set is exactly the old one minus matthew) and records their
macro-F1 every epoch. It never chooses anything; the run also saves the epoch the tiles would have
chosen (`best_tiles.pt`) and scores it on test at the end (`test_tile_selected`). That answers the
professor's question inside the same runs: same weights, same data, only the rule that picks the
epoch differs.

**Runs (queue sets in run_queue.ps1, in this order; `pc` = all of them).**

| set | runs | what |
|---|---|---|
| mval | 18 | siamese, then post_only and early; 3 seeds x (michael, fires); 64 px; `<model>_mval_<setting>_s<seed>` |
| mval_mask | 12 | siamese with and without the footprint mask, 96 px crops (Section 28); `siamese_mval_{mask96,c96}_<setting>_s<seed>` |
| nofloods_seeds | 4 | seeds 1 and 2 of Section 24 (post_only, siamese) on the **old** setup: without matthew and the floods, michael's training data would keep only ~190 minor-damage buildings, so the result would not be about floods |
| refit | later | the chosen model on all training disasters, `--select-last`, epochs from the matthew runs |

**Report.** `python -m xbd_damage.val_protocol --runs <runs>` writes `reports/results/val_protocol.md`:
per model the matthew val, the tile val (recorded), the test with matthew's epoch (the official number),
the test had the tiles chosen, and the old tile-validated runs; whether each validation ranks the
models like the test; Spearman between each validation and test over the runs; the epoch-choice
comparison inside the runs; the mask and no-floods tables; the refit epoch counts. With 3 models and 9
runs per setting the ranking evidence is weak, and the report says how many runs each number rests on.

**Training speed.** On Windows `--workers 0` made the GPU wait for the per-image Python loading.
`train.py` now uses `batches.FastBatches` by default: one batch is a single index into the in-memory
uint8 array, prepared by a background thread, and the flips / rotations and normalisation run on the
GPU (same augmentation as before). Every epoch logs the GPU utilisation (nvidia-smi) and the share of
time spent waiting for data (`train_log.csv`, `results.json`). On machines with less RAM than the
crops, `--mmap-dir` reads them through memory-mapped files.

**PC.** scripts/pc/ holds the one-click setup for the training PC (SETUP.bat: Git, Python, CUDA
PyTorch, tests, smoke runs) and START_FIRST_RUN.bat / START_TRAINING.bat (the queue, results pushed to
the matthew-val branch after every run). docs/PC_SETUP.md has the steps.

**First run (5 Dec, `siamese_mval_michael_s0`, run log R26).** The pipeline works: 87 s per epoch on
the RTX 3060, GPU about 90% busy, 9% of the time waiting for data. But it shows a weak point of
matthew for the michael setting. Matthew holds most of the minor-damage examples, so without it
the training set keeps only 1,565 minor buildings (2.7%). The model then almost never predicts
minor (3 of matthew's 4,950, 6 of michael's 2,288), minor F1 is about 0 on both, and matthew
macro-F1 stays flat between 0.21 and 0.25 over all 10 epochs. Matthew picked epoch 1 (michael test
0.288), the tiles would have picked epoch 8 (0.302). With a curve that flat, the epoch choice is
mostly noise. The fires setting keeps michael's minor buildings in training, so it should suffer
less. How we handle this is decided on the validation side only (nothing here was chosen on test).

**Results, 18 matthew runs (6 Dec, run log R26, `reports/results/val_protocol.md`).** Test macro-F1
with the epoch matthew picked, mean ± sd over 3 seeds:

| model | michael | old (tiles, matthew in training) | fires | old |
|---|---|---|---|---|
| post_only | 0.315 ± 0.053 | 0.362 ± 0.017 | 0.280 ± 0.030 | 0.359 ± 0.023 |
| early | 0.300 ± 0.010 | 0.373 ± 0.015 | 0.345 ± 0.002 | 0.371 ± 0.019 |
| siamese | 0.290 ± 0.016 | 0.359 ± 0.011 | 0.359 ± 0.040 | 0.407 ± 0.006 |

What we take from it:

The one-line version for the report: **matthew gives a realistic estimate of performance on an
unseen disaster, but it does not choose models or epochs better than the tiles.**

- **Matthew fixed the level.** The tiles still say 0.65 to 0.69 while the test is 0.28 to 0.36, a gap
  of about 0.35. Matthew is always a bit below the test, by 0.00 to 0.08: on michael by 0.05 to 0.07,
  on the fires by 0.00 (post_only) to 0.08 (siamese, 0.280 vs 0.359). So for "how well does this work
  on a disaster we never saw", matthew is close and the tiles are far off.
- **Matthew did not fix model selection.** Over the 9 runs per setting, Spearman between matthew val
  and test is -0.67 on michael, so it ranked the runs roughly backwards, and +0.17 on the fires (tiles:
  -0.80 and +0.22). Inside the same runs, the epoch the tiles would have picked scores higher on test
  in both settings (5 of 9 runs on michael, 6 of 9 on the fires, mean +0.015 and +0.013). We should not
  claim matthew picks better models or epochs.
- **On michael, matthew's score mostly measures minor damage.** Matthew is 49.5% minor (4,950 of
  10,000). Without matthew in training the model almost never predicts minor (matthew minor F1 0.016 to
  0.039), so matthew's macro-F1 sits flat around 0.24 and its epoch choice is noise: 3 of the 9 michael
  runs, one per model, picked epoch 1. post_only seed 0 stopped at epoch 1 and scored 0.255 on test,
  which is where post_only's 0.053 sd comes from (the other two seeds: 0.341 and 0.349).
- **On the fires, the model was picked on a wind hurricane.** Matthew's class mix rewards being good at
  minor damage, but the fire test is mostly no damage vs destroyed (147 minor buildings out of 20,000).
  early's lead over siamese on matthew comes mostly from minor F1 (0.306 vs 0.200); on the fire test
  siamese wins through destroyed (0.640 vs 0.573). That likely explains why the rule chose early.
- **Most of the drop from the old numbers is the missing training data, not the epoch rule.** Even
  with the tiles' epoch, the new runs score 0.02 to 0.07 below the old ones. Matthew is the biggest
  hurricane with minor damage, so on michael the model loses most of its minor examples (see the first
  run above). On the fires the drop is smaller for early (0.345 vs 0.371) and bigger for post_only.
- **Ranking changed.** On michael matthew can't separate the models (0.238 to 0.244) and the test
  order is post_only > early > siamese, but post_only's sd is 0.053, so this is not a real ranking.
  On the fires matthew picks early (0.316 vs 0.28); on test siamese is 0.014 higher but with sd 0.040,
  while early is very stable (sd 0.002).
- **Final model, by the rule we fixed before the results:** michael post_only, refit 8 epochs (median
  of 1, 9, 8); fires early, refit 6 epochs (median of 7, 4, 6). The michael pick is **a tie, not a
  choice**: siamese 0.244 and post_only 0.243 on matthew, 0.001 apart on a flat score, and the rule's
  tie-break took the cheaper model. Refit run on 6 Dec, results below.
- **3-class view** (no damage / damaged / destroyed): michael 0.39 to 0.44, fires 0.38 to 0.48. The
  fires test has only 147 minor and 95 major buildings (15,761 no damage, 3,997 destroyed), so the
  4-class macro-F1 there leans a lot on two tiny classes.

**No-floods test, now 3 seeds (Section 24 setup, `reports/results/nofloods_seeds.md`).** Macro-F1 does
not move: post_only -0.003, siamese +0.009, both inside the seed spread and the ensemble CIs include 0.
Major-damage F1, which is what the flood explanation is about, behaves differently per model:

| model | major F1 with floods | without | per-seed diff [95% CI] |
|---|---|---|---|
| siamese | 0.111 ± 0.045 | 0.179 ± 0.013 | +0.063 [+0.028, +0.095], +0.115 [+0.085, +0.147], +0.025 [-0.014, +0.065] |
| post_only | 0.130 ± 0.060 | 0.144 ± 0.028 | +0.031 [+0.002, +0.060], +0.076 [+0.043, +0.116], -0.065 [-0.093, -0.037] |

So the hypothesis holds partly, for siamese only: without the floods its major F1 goes up in every
seed (CI excludes 0 in 2 of 3), and the seed-to-seed spread shrinks a lot. But it pays for it in minor
(-0.034), so macro-F1 stays the same. The prediction counts show why: without the floods siamese
predicts major more often (284 to 420, 177 to 369 and 255 to 295 buildings per seed), which helps
major F1 and costs minor. For post_only the effect flips sign between seeds. Our reading:
the floods do confuse the change-aware model about what major damage looks like, but they are not the
main reason the macro-F1 is low on michael.

**Final refit (6 Dec, run log R27, `reports/results/final_{michael,fires}.md`).** The chosen model on
all training disasters with matthew back in, the epoch count fixed on matthew, the last epoch kept
(`--select-last`), seeds 0 to 2. The val tiles stay out of training and are only logged, so nothing
here was picked on any score.

| setting | final model | test macro-F1 | 3 classes | F1 no / minor / major / destroyed | ensemble | ECE (ens.) |
|---|---|---|---|---|---|---|
| michael | post_only, 8 epochs | 0.357 ± 0.018 | 0.465 ± 0.021 | 0.754 / 0.244 / 0.113 / 0.317 | 0.362 | 0.178 |
| fires | early, 6 epochs | 0.380 ± 0.015 | 0.507 ± 0.019 | 0.848 / 0.013 / 0.033 / 0.625 | 0.392 | 0.044 |

- **Putting matthew back is worth it.** Against the matthew-validated runs of the same model, the ensembles
  gain +0.034 [+0.017, +0.050] on michael (minor F1 goes from 0.087 to 0.244) and +0.024 [+0.017,
  +0.030] on the fires.
- **The final numbers land where the old tile-selected ones were.** michael -0.001 [-0.011, +0.009]
  against the old post_only; fires +0.010 [+0.006, +0.015] against the old early, but per seed that is
  +0.032, -0.018, +0.014, so it's inside the seed spread and we don't count it as a gain. So the old
  numbers were not inflated by how we picked epochs, but now nothing in the pipeline touched the test.
- **What the fixed rule cost us.** On the fires the old siamese scored 0.407 on test and the final early
  model 0.380. Matthew preferred early, and we stuck with that on purpose, because switching to siamese
  now would mean choosing on the test. We report it as is. Most likely cause: matthew rewards minor
  damage, which the fire test barely has (see above).
- **The final michael model is badly calibrated.** ECE 0.178 for the 3-seed ensemble, against 0.104
  for the matthew-validated post_only (the old tile-selected one was 0.173). The fires model is fine
  (0.044).
- **Fires minor and major are still near 0** (0.013 and 0.033, with only 147 and 95 test buildings), which
  is why the 3-class view matters there. Better minor/major handling is future work.
- **Not in the final model: the hazard context.** Its fires result (0.417) uses the final NIFC fire
  perimeters, which are close to "where it burned", so it's a possible label leak and not just an
  untested choice. On top of that it was kept after looking at test numbers. In the report it goes in
  as exploratory, with the leak warning next to the number. ResNet-50 (0.392, one seed) is in the same
  spot without the leak issue: kept after looking at test, never validated on matthew.

## 30. Fixed epoch rule: 12 epochs + SWA of epochs 9-12 (written 10 Dec 2026, 18:40 Beirut, before any run that uses it)

**Why.** With hurricane-matthew as the validation disaster (Section 29), the Matthew macro-F1 is almost
flat across epochs (about 0.21-0.29 from epoch 1 to 10 in every run), and per-run selection picked
epoch 1 in three runs. Choosing the epoch per run on a flat, noisy curve selects noise. The 64 px
Matthew runs of 6 Dec showed the same thing (Spearman between Matthew and test ranking of epochs
about -0.67 on michael).

**Rule (applies to every run from now on, candidates and final models alike).**
- Train a fixed 12 epochs with the cosine schedule (T_max = 12).
- The model used is the SWA model: the plain average of the weights after epochs 9, 10, 11 and 12
  (`--swa-last 4`), with the batch-norm statistics recomputed afterwards on the training data
  (one pass, augmentation off, cumulative average). No per-run epoch selection.
- Matthew is used only to compare *variants* (mean over seeds 0, 1, 2 of the SWA model's Matthew
  macro-F1). The per-epoch Matthew and tile curves are still logged, and the test score the old
  rule would have given (epoch with the best Matthew macro-F1) is stored as
  `swa.test_if_val_selected_epoch_DIAGNOSTIC` in results.json. It is never used to choose anything.
- The earlier per-epoch numbers (6 Dec runs, 10 Dec mask runs) stay in the report for transparency.

**Implementation.** `train.py --swa-last K`: running mean of the float weights in float32 after each
of the last K epochs (`swa_update`), stored in last.pt so a crashed run resumes with the average
intact; at the end `swa_apply` + `recompute_bn` and the result is saved as best.pt.
Tests: `tests/test_swa.py` (the average equals the mean of the snapshots, BN statistics equal the
data statistics, a run killed inside the SWA window and resumed gives the same weights as an
uninterrupted run, end-to-end run with resume). Fallback if this could not be made to work and
tested within 1.5 h: fixed 10 epochs, last epoch. (Not needed if the tests pass; recorded in Section 31.)

## 31. Final phase: candidates on Matthew, decision rule, final models (written 10 Dec 2026, 18:40 Beirut, before the Phase 1 runs)

### 31.1 Base and candidates (Phase 1)

Base per setting, already fixed by the 6 Dec rule: **michael -> post_only, fires -> early fusion**,
ResNet-18 ImageNet, 64 px crops upsampled to 128, batch 64, AMP, sqrt class weights, AdamW 3e-4,
hurricane-matthew as validation disaster (never trained on), tile validation recorded only
(`--diag-tile-val`), the Section 30 epoch rule. Seeds 0, 1, 2. Run names `p1_<variant>_<setting>_s<seed>`.

Each candidate changes ONE thing on top of the base:

| id | change | compared against |
|---|---|---|
| C2 | `--class-weights inverse` instead of sqrt | base |
| C1 | hazard / terrain context branch (`--context context_hazard.csv --context-features generic`, dropout 0.3) | base |
| C1-noperim (fires only) | C1 with the wildfire perimeters treated as missing (`--context-noperim`) | base |
| C3 | footprint mask channel on 96 px crops (`--mask`) | base on 96 px without the mask (`c96`) |
| C4 | ResNet-50 backbone | base |

Queue order (cheapest first, so a complete decision exists early): base -> C2 -> C1 (+ noperim) ->
C3 (c96 base, then mask96) -> C4 -> the two missing no-floods seeds (old setup, Section 24).

**Deviations from the written plan, decided before any Phase 1 result:**
- The PC has only the 96 px crops (the 64 px shards are on the laptop). The 64 px shards for the
  base, C1, C2 and C4 are made on the PC by downsampling the 96 px crops (`scripts/pc/derive_crops64.py`):
  same window around the building, one extra bilinear step. They are not byte-identical to the
  original 64 px shards, so the new base is compared with the old numbers only as a level, never paired.
- `data/context_hazard.csv` is not on this PC. C1 / C1-noperim jobs are skipped by the queue until the
  file is in `xbd_work\`; if it is still missing when Phase 2 is decided, C1 is reported as not run
  (dropped, not "not kept").
- The no-floods seeds 1 and 2 were reportedly run on the friend's laptop on 6 Dec, but their
  results.json files are not available here, so they are added at the end of the queue (old setup,
  10 epochs, tile validation, matthew in training, on the derived 64 px crops).
- Crashes: this PC has random hard crashes of python.exe (0xC0000005 / 0xC0000409, also once a
  `SystemError` inside the torchvision import, which points to memory instability, not to our code).
  Each job gets 3 attempts in a row and a second pass of 3 at the end of the queue, each attempt
  resuming from the last finished epoch. Resuming restores weights, optimiser, scheduler, AMP
  scaler, RNG states and the SWA average, so a resumed run is the same experiment.

### 31.2 Decision rule (Phase 2; uses ONLY Matthew numbers)

For each setting separately (michael and fires may end with different configs):
1. A candidate is **kept** if (a) its Matthew macro-F1, mean over seeds 0-2 of the SWA model, beats the
   mean of its reference (base, or c96 for C3) by more than max(sd_candidate, sd_reference)
   (sample sd over the 3 seeds), AND (b) at least 2 of its 3 seeds are above the reference mean.
2. Fires: if C1 is kept, the final model uses C1-noperim if C1-noperim is also kept (safer, no
   near-label feature). If only C1 with perimeters is kept, it is used but flagged in every table.
3. If several candidates are kept: train the combination (all kept together), 3 seeds, Matthew
   validation, same epoch rule. The combination is used if it beats the best single kept candidate
   by the rule in 1 (the best single kept candidate = the highest Matthew mean); otherwise the best
   single kept candidate is used. C3 in a combination means 96 px crops + mask.
4. If nothing is kept: the final model is the base.
5. If a candidate has fewer than 3 finished seeds when the decision is made, it is not kept
   (most conservative; written down in the decision record).
6. Test numbers of Phase 1 runs exist in their results.json (train.py always scores test), but the
   decision script reads only `val` (Matthew) fields, and the Phase 1 test tables are generated only
   after the decision is recorded here with date and time.

### 31.3 Final models (Phase 3)

The chosen config per setting is retrained with hurricane-matthew back in training (default tile
split, the tile validation is then just a log), same epoch rule (12 epochs + SWA 9-12, no selection),
seeds 0, 1, 2. Test is scored once per model and for:
- each seed;
- the 3-seed ensemble (mean of the softmax probabilities);
- **the 3-seed ensemble + 4-way flip TTA (identity, horizontal flip, vertical flip, both), applied
  identically to the pre crop, the post crop and the mask. This is the official final number,
  decided now.**
Reported: 4-class macro-F1, xView2 damage-F1 (harmonic mean), per-class F1 with support counts,
ordinal MAE, accuracy, 3-class macro-F1 (no / damaged = minor + major / destroyed), ECE before and
after ensembling, paired tile-bootstrap 95% CIs vs (b) the Phase 1 base with the new epoch rule. The
comparison with (a) the old best models (old protocol) uses their reported numbers only (their
predictions are not on this PC), so it is a level comparison without a paired CI.
Fire results are always given with and without the perimeter features if C1 is in the final model.

### 31.4 Additions of 10 Dec 2026, 19:35 Beirut (before any Phase 1 run finished)

- **Crash and reboot handling.** The PC blue-screened at 18:56 (bugcheck 0x3B, ILLEGAL_INSTRUCTION;
  other programs crashed in the same hour), which points to hardware instability; the random
  python.exe crashes are most likely the same thing. `scripts/pc/resume.ps1` is now the only entry
  point: a Startup-folder entry starts it after every logon, it takes over from older copies, skips
  finished runs and resumes interrupted ones from their last finished epoch. `run_phase.ps1` also
  ends a python process that wrote results.json but does not exit within 3 min, or that writes no
  output for 25 min, and retries it.
- **Order.** C1 / C1-noperim run last (after C2, C3, C4 and the no-floods seeds), because
  context_hazard.csv is not on this PC yet; resume.ps1 fetches it from origin/matthew-val before the
  C1 list if git can reach GitHub. If it is not there when the other candidates are done, C1 is
  reported as **not run** (not as "not kept").
- **Sanity checks before Phase 2 uses a run** (`xbd_damage.sanity`, numpy only), applied to every
  Phase 1 run, especially runs that were resumed after a crash:
  1. results.json complete: 12 epochs logged, epochs numbered 1..12 without gaps or repeats, SWA over
     epochs 9-12, split_info shows hurricane-matthew only in val and the test disasters only in test;
  2. every logged train loss and validation score is finite (no NaN / inf), and the train loss of
     epoch 12 is below that of epoch 1;
  3. Matthew macro-F1 and test macro-F1 between 0.10 and 0.60, no class with F1 = 0 in both Matthew
     and test, the model does not predict a single class for > 95% of Matthew buildings;
  4. within a variant, no seed more than 0.08 macro-F1 (Matthew) from the median of the 3 seeds.
  A run failing 1-3 is rerun from scratch once (its folder moved to runs/_failed/); a variant failing 4
  is flagged, kept in the tables, and the outlier is inspected. The thresholds were fixed here
  before any Phase 1 result existed. Test numbers enter only as a range check (bug detection),
  never into a decision.
- **Flood hypothesis with 3 seeds (added 19:50, before any of these runs).** The no-floods test
  (Section 24) needs its reference on the same crops for a paired CI, and the 6 Dec seeds 1-2 are not
  on this PC. So the old setup (tile validation, 10 epochs, matthew in training, derived 64 px crops)
  is run for post_only and siamese on michael, seeds 0-2, with and without the three flood disasters
  (`floods.csv`, after the Phase 1 candidates). Reported: per-seed and ensemble macro-F1 and
  major-damage F1, paired tile-bootstrap CI of (no floods - all). It answers a question; it decides
  nothing.
  **Cancelled at 19:55, before any of these runs started:** the GitHub sign-in on this PC at 19:51
  showed that the 6 Dec work was pushed (commit 007e232), including the no-floods seeds 1-2 with
  per-seed paired CIs (`reports/results/nofloods_seeds.md`). Item 0.3 is therefore satisfied; the two
  extra no-floods seeds at the end of `phase1a.csv` (derived 64 px crops) are kept as a replication on
  this PC only. The 6 Dec Matthew runs and refits are now verified from the branch summaries
  (`reports/results/val_protocol.md`, `final_{michael,fires}.md`), not "unverified, from PDF"; their
  per-run results.json files were not pushed.
- **Hazard file (19:55).** `data/context_hazard.csv` arrived on origin/matthew-val (commit 871939a) and
  is copied to `xbd_work\`, so C1 and C1-noperim will run (still last in Phase 1).

### 31.5 One code version for all Phase 1 runs (10 Dec 2026, 20:15 Beirut)

**What the merge changed.** Merging the 5-9 Dec commit (007e232) with the 10 Dec work changed one
file on the training / scoring path: `metrics.py` (both sides had added a 3-class score; the merged
file keeps the friend's `three_class(cm)` and stores it in results.json through `three_class_view`).
`train.py`, `datasets.py`, `models.py`, `batches.py`, `utils.py`, `fusion.py`, `labels.py` and
`splits.py` are byte-identical before and after. `summarize()` before and after the merge gives the
same output (compared as JSON) on 3,011 cases: 3,000 random label sets, including absent classes, and
the 11 real prediction sets of the 10 Dec mask runs. So **no finished run is affected by the merge**.

**Why the finished Phase 1 runs are still rerun.** Until 20:15 the PC trained from an unpacked copy
of the branch with the 10 Dec edits on top, not from a git checkout, so those runs cannot name a
commit. To make "every Phase 1 run used the same code" checkable rather than argued, the PC now
trains from a clean checkout of origin/matthew-val, and `train.py` writes
`results.json["code"] = {git_commit, git_dirty, src_sha256}` (sha256 over the package source with
line endings normalised). The Phase 1 runs finished before the switch (base and the first C2 runs,
about 45 min of GPU time) are moved to `runs/_premerge_p1/` and rerun from scratch. Their numbers
are kept only as a reproducibility check (same code apart from the equivalent `metrics.py`, same
seeds; the differences come from non-deterministic GPU kernels). Phase 2 uses only runs whose code
record shows the same commit and source hash, with git_dirty = false; `xbd_damage.sanity` lists the
code versions it finds and flags any run without a record.

### 31.6 Second blue screen, 10 Dec 20:16 (written 22:35, before any Phase 1 run on the merged code)

The PC crashed again about 15 s after the switch of 31.5 had checked out the merged code. Every file
written in those seconds was left as zero bytes (the whole working copy, including `train.py` and
`resume.ps1`, which is also why the queue did not restart at the next sign-in). The push itself had
completed (origin/matthew-val 89e2b86), so the working copy is rebuilt as a fresh clone from GitHub
(the old folder is kept as `EECE_693_Project_broken_2015`), the virtual environment is moved over,
and the full test suite runs before the queue restarts. `train.py` now also survives an unreadable
best.pt in the optional diagnostic (`test_if_val_selected_epoch_DIAGNOSTIC` is then null). No run
had started on the merged code, so all Phase 1 runs still use one commit.

### 31.7 A number comparable with the literature: leave-one-event-out (written 10 Dec 2026, 22:58 Beirut, before these runs)

Published unseen-disaster results are mostly pooled over many held-out events (e.g. a 2026
leave-one-event-out study: 4-class macro-F1 0.433 for a patch-only model, 0.503 with a neighbour graph
and disaster conditioning, on all of xBD including the tier-3 events). Our michael / fires numbers are
single hard events, so they cannot be set next to those. To have a comparable number we add one
leave-one-event-out sweep with a fixed, pre-declared configuration: early fusion (pre and post stacked,
the patch-only design), ResNet-18, 64 px crops, 12 epochs + SWA 9-12, seed 0, each of our 10 disasters
held out once and everything else trained on (no validation is needed because nothing is selected;
the 10% tiles are only logged). Reported: pooled 4-class macro-F1 over the 10 held-out events (all
predictions together, as in that study), the mean of the per-event macro-F1, and per-event results.
It chooses nothing and changes nothing in the final model. Differences that remain and are stated
next to the comparison: 10 disasters capped at 10,000 buildings each (they use all of xBD including
tier 3), different crop protocol, one seed. Runs after the Phase 1 candidates (`loeo.csv`; the Phase 3
final models are inserted before it when Phase 2 is decided).

### 31.8 Second group of candidates, aimed at minor vs major (written 11 Dec 2026, 03:36 Beirut, before these runs)

Ten ideas were proposed on 11 Dec for the weak minor / major classes. Triage, by what already exists
and what can plausibly help in the time left:

| idea | status | decision |
|---|---|---|
| siamese fusion [F_pre, F_post, abs(F_post - F_pre)] | already our `siamese` model; compared on Matthew on 6 Dec (Section 29) | not rerun |
| sqrt inverse-frequency class weights | already the default of every run | not rerun |
| inverse-frequency weights | C2 of Phase 1 | done |
| focal loss, gamma = 2 | new | **C5** |
| ordinal classification | new | **C6** |
| attention fusion | new model family; with 64-96 px crops and our data size, little expected beyond the abs-difference siamese head; days of work to validate | future work |
| building-centred crops with context | already: every crop is a square 1.5 x the building's larger side, centred on it (crops.py); footprint mask = C3 | done |
| synchronized geometric augmentation | already: same flip / rot90 for pre, post, mask (batches.dihedral) | done |
| mild brightness / contrast jitter | new; can help across disasters (different sensors, sun, haze) | **C7** |
| CLAHE | a fixed contrast re-mapping of every image; overlaps with C7 and the ImageNet normalisation; adds a dependency and a data rebuild | not run |
| multi-scale features | 64 vs 96 px input is in Phase 1 (base vs C3 reference); a feature pyramid is a new architecture | future work |
| contrastive auxiliary loss | needs pair / batch design and tuning of a second loss weight; uncertain on 4 classes with label noise | future work |
| hard-example mining | focal loss is the soft, standard form of it (C5); explicit mining of minor/major confusions would push the model at the most ambiguous labels | covered by C5 |

**Definitions (one change each on top of the base: michael post_only, fires early, 64 px, sqrt
weights, 12 epochs + SWA 9-12, Matthew validation, seeds 0-2):**
- **C5 focal:** loss = sum_i w_{y_i} (1 - p_{i,y_i})^2 (-log p_{i,y_i}) / sum_i w_{y_i}, same sqrt
  class weights, gamma = 2.0 fixed (not tuned).
- **C6 ordinal:** 3 outputs = log-odds of P(damage > k), k = 0, 1, 2; loss = class-weighted sum of
  the three binary cross-entropies; class probabilities from the cumulative ones made non-increasing
  (models.ordinal_probs); prediction = most likely class, so the metrics and TTA are unchanged.
- **C7 photometric:** brightness factor and contrast factor each ~ U(0.9, 1.1), drawn independently
  for the pre and the post image of each training building (strength 0.1, fixed); geometry and the
  mask are untouched.

**Same code for each comparison.** These options are a new commit. The Phase 1 runs of 31.1 stay on
d90fb46. The new candidates run from a second, clean checkout at the new commit, together with a
rerun of the base there (`p1b_base`, 3 seeds x 2 settings), and each new candidate is compared only
with `p1b_base` (same commit). The keep rule is 31.2 unchanged. Because more candidates mean more
chances that one passes by luck, the number of candidates tried (C1, C1-noperim, C2, C3, C4, C5,
C6, C7) is reported next to the decision; the rule (gain > larger seed sd AND 2 of 3 seeds above
the reference mean) was fixed before any of them ran.

### 31.9 How kept candidates are combined (written 11 Dec 2026, 09:07 Beirut, before any C1 / C5-C7 result)

Two pairs of candidates cannot be switched on together in our code: C5 (focal loss) with C6 (ordinal
head, which has its own binary loss), and C7 (photometric jitter, fast loader only) with C1 / C1-noperim
(context runs use the DataLoader). If both members of such a pair are kept for a setting, the
combination takes the one with the higher Matthew mean and drops the other (recorded). C3 in a
combination means 96 px crops + mask; C1-noperim replaces C1 as in 31.2.2. The combination (`p2_combo`)
and the final models (`p3_final`) run from the clean checkout of the latest commit (`EECE_693_Project_B`),
which contains every option; `scripts/make_phase23.py` writes their job lists from the decision JSON,
so no option is typed by hand.

### 31.10 Cut-off if the PC stays down (written 11 Dec 2026, 10:31 Beirut; the PC has been offline since about 05:00)

The Phase 2 decision is taken when the Phase 1 lists are finished, or at **Sat 12 Dec 04:00 Beirut at
the latest**, whichever comes first. A candidate without 3 finished seeds at that moment is reported
as "not run (time)" and is not kept (31.2.5). The order on the PC already puts the oldest candidates
first (C1, then the base rerun and C5-C7), so whatever is cut is the most recent addition. The final
models (about 1 h of GPU time) and the single test evaluation come right after the decision; the
leave-one-event-out sweep and the rerun of the lost mask run come after them and are dropped first if
time runs out. Nothing about the decision rule itself changes.

### 31.11 C8: CLAHE (written 11 Dec 2026, 16:24 Beirut, before any C5-C8 run)

Proposed again on 11 Dec. Reconsidered: unlike colour inversion, CLAHE is a non-linear, local
re-mapping that the first convolution cannot reproduce, and it can reduce radiometric differences
between pre and post acquisitions and between disasters, which is our main problem (domain shift);
it also needs no data rebuild (applied on the fly, about 17 ms per batch). Expected effect: uncertain,
possibly negative (it amplifies noise in flat areas and can exaggerate texture on small crops).
**C8 = CLAHE on the Lab lightness channel, clip limit 2.0, 4 x 4 tiles, applied to pre and post and to
every split (preprocessing, not augmentation).** Same keep rule, compared with `p1b_base`. To keep one
commit for the whole second group, the second checkout is moved to the commit that contains C8
before any p1b run starts (none had started at 16:24), so p1b_base and C5-C8 all run from it.
Candidates tried in total: C1, C1-noperim, C2, C3, C4, C5, C6, C7, C8.

### 31.12 Data experiment: add the xBD Tier 3 disasters (written 11 Dec 2026, 18:20 Beirut, before any Tier 3 crop or run exists)

Question: does training on more disasters help more than the model changes did? Nine model
changes (C1-C8) were tried; so far none moved the Matthew score by more than about 0.01. Here only the
data changes.

- *Data.* `tier3.tar.gz` from xview2.org (official SHA1 `5bf6aaf8a71980b633fb4661776a99a200891de5`,
  checked before use), 9 disasters: joplin-tornado, moore-tornado, tuscaloosa-tornado, lower-puna-volcano,
  nepal-flooding, pinery-bushfire, portugal-wildfire, sunda-tsunami, woolsey-fire. Crops built with the
  same code and settings as before (`crops.py --size 96 --mask --context 1.5 --max-per-disaster 10000
  --seed 0`, then `derive_crops64.py`). They go into NEW folders `crops96_full` / `crops64_full` that hold
  copies of the 10 existing shards (unchanged) plus the 9 new ones. `crops64` / `crops96` are not
  touched, so no Phase 1-3 run can pick up Tier 3 by accident.
- *Leakage.* `woolsey-fire` is the same event as our test disaster `socal-fire` (our hazard file maps
  socal-fire to the WOOLSEY and HILL perimeters), so in the fires setting it is excluded from training
  and validation (`--exclude-train woolsey-fire`). The michael setting keeps it. The build script
  asserts that no Tier 3 disaster is named like hurricane-michael, hurricane-matthew, santa-rosa-wildfire
  or socal-fire. Class weights are recomputed by the training code from the training disasters only.
- *Configuration.* Per setting, the configuration that the Phase 2 rule (31.2) picks; the base
  configuration if no candidate is kept. Never chosen by test results. If the picked configuration
  uses the hazard context (C1), the context file does not cover Tier 3, so this experiment uses the
  base configuration instead and says so.
- *T1 (the comparison).* Same as the Phase 1 runs of that configuration (Matthew as validation,
  12 epochs + SWA of epochs 9-12, seeds 0, 1, 2), with `crops64_full` (or `crops96_full`) as training
  shards. Reference = the Phase 1 runs of the same configuration and seeds. Epochs stay at 12, so T1 also
  takes more gradient steps per run; this is part of "more data" and is stated in the report.
  "Tier 3 helps" = the 31.2 keep rule on the Matthew macro-F1. Test (4-class and 3-class macro-F1,
  per-class F1 with support, paired tile-bootstrap 95 % CI against the reference) is reported, never
  used to decide.
- *T2 (full-data final model).* Only if T1 is kept: retrain like Phase 3 (Matthew in training, 3 seeds),
  one test evaluation with the 3-seed ensemble + 4-way flip TTA. Reported NEXT TO the Phase 3 final
  model; the Phase 3 final model on the 10 disasters stays the official number of the project.
- *Priority.* After the Phase 3 final models and the TTA evaluation; before `loeo.csv` and
  `mask_redo.csv`. If behind: drop T2 first, then T1 seeds 1-2 (with fewer than 3 seeds T1 is reported
  as inconclusive).
- *Mixture of experts* (one model per disaster type with a router) is a separate, later experiment that
  gets its own written rule before it runs.

### 31.13 C6 crashed after training: fix in the diagnostic only (written 11 Dec 2026, 19:10 Beirut, before any C6 result exists)

All C6 (ordinal) runs trained their 12 epochs + SWA and then crashed in the tile-validation
*diagnostic* (it rebuilt the model with 4 outputs instead of the 3 ordinal logits), before writing
`results.json`; no C6 number exists yet. The fix (commit after 34a8ff9, one line in `train.py`) only
touches that diagnostic. The C6 runs are not retrained: they resume from their `last.pt` (written by
34a8ff9 after epoch 12, SWA already applied) in a third clean checkout at the fixed commit, which only
evaluates. Their `results.json` therefore records the fixed commit; the weights are exactly those trained
by 34a8ff9, like the other p1b runs. The end-to-end tests now pass `--diag-tile-val` as the real runs do.

### 31.14 Phase 2 decision (applied 11 Dec 2026, 21:30 Beirut; Matthew macro-F1 only, no test number used)

The 31.2 rule applied by `xbd_damage.decide` to all 9 candidates (C1, C1-noperim, C2, C3, C4, C5, C6,
C7, C8; 3 seeds each; tables in `reports/results/phase2_decision.md`). Sanity checks passed for all
69 runs (p1_: one code version d90fb46; p1b_: 34a8ff9, and d0794bc for the C6 evaluation, see 31.13).

- **michael: C6 ordinal head is kept** (Matthew 0.2751 +- 0.0124 vs 0.2620 +- 0.0027 for the second-group
  base; difference 0.0131 > margin 0.0124; 2 of 3 seeds above the reference mean). Only one candidate is
  kept, so there is no combination. It passes the rule by a small margin (0.0007), which the report states.
- **fires: no candidate is kept** (C6 is the closest, +0.0070 vs margin 0.0145) -> base configuration
  (early fusion, ResNet-18, CE with sqrt weights).
- Phase 3 final models: michael = post_only + `--ordinal`, fires = early fusion base; 12 epochs + SWA 9-12,
  Matthew in training, seeds 0-2, from checkout C (d0794bc).
- Tier 3 T1 (31.12): michael = post_only + `--ordinal` (reference `p1b_c6ord_*`), fires = base with
  woolsey-fire excluded (reference `p1b_base_fires_*`); both from checkout C, whose training code is the
  same as 34a8ff9 (31.13).

### 31.15 Tier 3 T1 decision (applied 11 Dec 2026, 23:25 Beirut; Matthew only)

Sanity checks passed for the 6 T1 runs (one code version, d0794bc). The training disasters were checked
in `results.json`: woolsey-fire, santa-rosa-wildfire, socal-fire and hurricane-matthew are absent in the
fires setting; hurricane-michael and hurricane-matthew are absent in the michael setting.
- michael: Matthew 0.303 +- 0.015 vs 0.275 +- 0.012 (reference `p1b_c6ord_michael`), +0.028 > margin
  0.015, 3/3 seeds above -> **kept**. T2 (Matthew in training, `crops64_full`, `--ordinal`, 3 seeds,
  ensemble + TTA) is queued before `loeo.csv`, as written in 31.12.
- fires: Matthew 0.262 +- 0.008 vs 0.293 +- 0.015 -> **not kept**. No T2 for fires. The fires test
  improved (+0.067, CI [+0.053, +0.083]). This is reported, and it does not change the decision
  (rule 1). It is listed as a limitation of using one hurricane to validate a fire model.
Results: `reports/results/tier3_results.md`.

### 31.16 Step 1 of the "experts" track: two views of each building (written 12 Dec 2026, 00:55 Beirut, before any run of it)

Motivation: on Michael most errors are no-damage <-> minor (`final_results.md`), and small roof damage
may be diluted in a crop that is 1.5x the building. The surroundings still carry information (debris,
neighbours), so both views are given.
- **Candidate (TV):** each 96 px crop (1.5x the building) is seen twice by the SAME encoder: whole (1.5x)
  and its centre 80% (77 px, a 1.2x window at full resolution). Both are resized to 128 and their pooled
  features are concatenated for the head (`--two-view 0.8`, `models.center_view`). This means 2x compute
  per building, the same encoder size, and a head with twice the inputs. No data is rebuilt.
- **Reference (R96):** the same configuration with the whole crop only, from the same 96 px shards. So the
  second view is the only difference.
- **Common to both:** michael setting, post_only + ordinal head (the Phase 2 choice), Tier 3 data
  (`crops96_full`, as T1 31.12/31.15 but at 96 px), Matthew as validation, `--diag-tile-val`, 12 epochs +
  SWA 9-12, seeds 0-2, one clean checkout (D) for both.
- **Decision:** the 31.2 keep rule on Matthew (TV vs R96). Test: reported only, paired tile bootstrap,
  4-class and 3-class, per-class F1 with support. Fires are not run: the fires test has 147 minor
  buildings, and Tier 3 was not kept for fires (31.15).
- **What it feeds:** step 2 (generalist + wind expert, its rule written before it runs) builds on TV if
  TV is kept, otherwise on R96. The official project number (0.405) does not change. This track is
  reported as an extra experiment next to T1/T2.

### 31.17 Step 2 of the experts track: generalist + wind expert (written 12 Dec 2026, 01:55 Beirut, before step 1 is decided and before any expert run)

- **Generalist G_s (s = 0, 1, 2):** the step-1 winner (TV if 31.16 keeps it, otherwise R96), i.e. the
  already-trained `s1_*_michael_s{s}` runs (Tier 3 data, Matthew held out).
- **Wind expert E_s:** starts from G_s's final weights (`--init-from .../best.pt`, the SWA model) and is
  fine-tuned only on the wind disasters of the michael training set: hurricane-florence,
  hurricane-harvey, joplin-tornado, moore-tornado and tuscaloosa-tornado. All other training disasters
  are dropped with `--exclude-train`. Michael (test) and Matthew (validation) are never trained on, as
  everywhere else. Fine-tuning: 3 epochs, lr 1e-4 (cosine), SWA over the 3 epochs with BN recomputed on
  the expert's training data, same seed and the same flags as G (ordinal head, views, `--diag-tile-val`).
  Class weights come from the expert's training data.
- **Router:** the disaster type is known when a disaster is assessed (Michael is a hurricane), so wind
  images go to G and E. Nothing is learned in the routing.
- **Combination:** P = 0.5 P(G_s) + 0.5 P(E_s), with weights fixed now and not tuned.
- **Fair reference:** two generalists, P = 0.5 P(G_s) + 0.5 P(G_(s+1 mod 3)). This way a gain cannot come
  from simply averaging two models.
- **Decision:** the 31.2 rule on the Matthew macro-F1 of these per-seed pairs (candidate vs reference).
  Test is reported only: the candidate's 3-seed ensemble (mean over s of 0.5 G_s + 0.5 E_s) against the
  3-generalist ensemble, with a paired tile bootstrap, 4-class and 3-class, per-class F1 with support.
- Michael only, for the reasons given in 31.16. A fire expert cannot be validated on Matthew (31.15), so
  it is not trained.

### 31.18 Step 1 decision: two views not kept (applied 12 Dec 2026, 02:35 Beirut; Matthew only)

Sanity checks passed (6 runs, one code version 0e07869). On Matthew, TV scored 0.285 +- 0.008 and R96
0.303 +- 0.007 (difference -0.018, 0/3 seeds above) -> **not kept**. Step 2 (31.17) therefore uses R96
(`s1_ref96_michael_s*`) as the generalist. Test, reported only: TV 0.474 vs R96 0.452 (ensembles), +0.022
[+0.007, +0.038]. Matthew and the Michael test disagree again on a small difference (see `val_protocol.md`).
Possible reasons are listed in `experts_track.md`. A median building is about 26 x 26 pixels in the
original imagery, so the 96 px crops are already enlarged and the centre view adds magnification, not new
detail.

### 31.19 Step 3: before + after for the Michael model (written 12 Dec 2026, 02:35 Beirut, before any of its runs)

- **Candidate model:** early fusion (pre and post stacked), otherwise exactly R96: `crops96_full`,
  ordinal head, Matthew as validation, `--diag-tile-val`, 12 epochs + SWA 9-12, seeds 0-2, checkout E.
  Runs `s3_early_michael_s{s}`.
- **3a:** the 31.2 rule on Matthew, `s3_early` vs `s1_ref96`.
- **3b (mixing the two inputs):** per seed, P = 0.5 R96_s + 0.5 EARLY_s, against the fair reference
  0.5 R96_s + 0.5 R96_(s+1 mod 3); the 31.2 rule on the Matthew macro-F1 of these pairs.
- **3c (full mixture):** only if step 2 (wind expert) AND 3b are kept. Per seed, P = (R96_s + EARLY_s + E_s) / 3,
  against three generalists (R96_s + R96_(s+1) + R96_(s+2)) / 3, with the 31.2 rule on Matthew.
- Test (all parts): reported only, 3-seed ensembles, paired tile bootstrap, 4-class and 3-class, per-class F1
  with support.

### 31.20 Steps 2-3 decisions (applied 12 Dec 2026, 03:35 Beirut; Matthew only, `scripts/experts_decide.py`)

Sanity checks passed (s2_*: 3 runs; s3_*: 3 runs; one code version 7d25dec. The s2 runs average all 3
fine-tuning epochs by design). The expert's training disasters were checked: hurricane-florence,
hurricane-harvey, joplin-tornado, moore-tornado, tuscaloosa-tornado.
- **Step 2, generalist + wind expert: kept.** Matthew 0.316 vs 0.297 for two generalists (+0.019 > margin
  0.008, 3/3 seeds). Test (report only): +0.012 [+0.004, +0.020].
- **Step 3a, before + after alone: not kept.** Matthew 0.267 vs 0.303 (-0.035, 0/3). Test +0.028 [+0.008, +0.049].
- **Step 3b, after-only + before/after mixture: not kept.** Matthew 0.274 vs 0.297 (-0.023, 0/3). Test +0.031
  [+0.016, +0.046].
- **Step 3c:** not run (it needs both step 2 and 3b).
Result of the experts track: the generalist + wind expert is the only configuration kept. Matthew and
the test agree on the wind expert (Matthew is itself a hurricane, the expert's own type). They disagree
on the before + after image, where Matthew says worse and the Michael test says better.

### 31.23 Neighbour context, version 1: tile-neighbour smoothing (written 12 Dec 2026, 05:30 Beirut, before any of its numbers)

Idea (proposed by Karim Zarzour): damage is spatially clustered, so a building's neighbours carry
evidence about it. Hasan and Yeum (2026) use GPS building graphs for this. Version 1 needs no training
and uses only predictions, never labels. For building i in tile t:
p'_i = (1 - lambda) p_i + lambda * mean_{j in t, j != i} p_j, where p are the model's class probabilities.
A building with no other building in its tile is left unchanged. A tile is 1024 x 1024 px (about 0.5-0.8
km per side), so tile-mates are within a few hundred metres. Crops carry `tile_id` but no coordinates, so
the neighbourhood is the tile.
- **Grid:** lambda in {0.1, 0.2, 0.3, 0.5}, chosen on Matthew only. lambda* = the value with the highest
  mean Matthew macro-F1 over 3 seeds. The rule is then applied to lambda* against lambda = 0 (same
  models): Matthew mean difference > max(sd) and >= 2 of 3 seeds above the lambda = 0 mean. Choosing
  lambda* on the same Matthew numbers makes the comparison slightly optimistic; the margin rule is the
  guard against that.
- **Models (Matthew held out):** michael = `s1_ref96_michael_s*` (Tier 3, 96 px, ordinal, the experts-track
  generalist); fires = `p1b_base_fires_s*`. Each setting is decided separately.
- **If kept for a setting:** lambda* is applied unchanged to that setting's final models (ensemble +
  TTA probabilities, smoothing per model before averaging), reported as "+ neighbours" next to the
  unsmoothed numbers with paired tile-bootstrap CIs. Per-class F1 is reported, because smoothing may
  hurt isolated damaged buildings. The official numbers do not change.
- **Version 2** (a small graph layer on frozen features, closer to the paper) gets its own rule, if there
  is time.

### 31.24 Neighbour context v1, michael: not kept (applied 12 Dec 2026, 05:40 Beirut; Matthew only)

Matthew macro-F1 (3 seeds, `s1_ref96_michael_s*`): lambda 0 = 0.303; 0.1 = 0.301; 0.2 = 0.298; 0.3 = 0.294;
0.5 = 0.288. lambda* = 0.1 is not kept (-0.002, margin 0.008, 1/3 seeds above). Each step of smoothing is
worse. On the Michael test (report only, lambda 0.1) the result agrees: 0.447 vs 0.452, difference -0.006
[-0.010, -0.001], lower for minor, major and destroyed. The fires decision follows once the PC is back.

### 31.25 Corrections to unverified statements (12 Dec 2026, 05:35 Beirut)

- 31.18 says "a median building is about 26 x 26 pixels in the original imagery". The pixel count is
  right (median area 666 px^2, `eda_summary.json`), but earlier chat explanations put the ground size at
  0.5 m per pixel. xBD imagery is about 0.8 m GSD (Hasan and Yeum 2026, Sec. 4.1); docs corrected.
- The Hasan and Yeum (2026) numbers were checked in the paper (Table 3): patch-only 0.433, disaster
  conditioning only 0.460, full model 0.503. Their graph is a kNN graph (k = 16) on building centroids.
  The paper does not state that it uses Tier 3; earlier docs said it did, and that is removed.
- Statements about annotator disagreement on the middle classes, and the SatMAE details, are marked
  "to verify" in the docs until a source is checked by the group.

### Note on 31.21-31.22 (12 Dec 2026, 07:35 Beirut)

Sections 31.21 (showcase full-data model: refit of the validated recipe with the wind expert) and 31.22
(AdaBN, test-time batch-norm adaptation) were written before any of their runs. Their code and job lists
were not run or tested on the PC yet, so they live on the branch `wip-showcase-adabn` and not on
`matthew-val`. Merge them here only after they have been tested and run.

### 31.26 Neighbour context v1, fires: not kept (applied 13 Dec 2026, 19:02 Beirut; Matthew only)

Matthew macro-F1 (3 seeds, `p1b_base_fires_s*`): lambda 0 = 0.293; 0.1 = 0.293; 0.2 = 0.292; 0.3 = 0.292;
0.5 = 0.289. lambda* = 0.1 is not kept (diff -0.0004, margin 0.0145, 2/3 seeds above the lambda = 0 mean).
Condition (a) of rule 31.2 fails: the change is far smaller than the seed spread. Each larger lambda is
lower again, as for Michael. The test is scored only as a report-only number at lambda 0.1, as for
Michael. The official fires number (0.410) does not change. Script: scripts/neighbour_decide.py
(decision run on 13 Dec, 19:01 Beirut, on copies of the PC's val_predictions.npz; before this entry was
written the test files were opened only to check their keys and building counts, no test score was computed).

### 31.28 Satellite-pretrained backbone (SatMAE), frozen, with a trained head (written 13 Dec 2026, 19:26 Beirut, before any of its runs)

Idea (TA's suggestion, asked for by Karim Zarzour): replace ImageNet pretraining by satellite pretraining. The released SatMAE ViT-Large/16 (fMoW-RGB, non-temporal, 224 px) is too large to fine-tune on our 8 GB GPU, so the encoder is frozen and only a small head is trained (transfer learning).
- Features: each post-disaster crop from crops64 (10 tier-1 disasters), upsampled to 224 (bilinear), normalised as the checkpoint expects; one 1024-d vector per building = mean of the patch tokens of the last block (CLS if the checkpoint has no pooled output), fp16 inference, no augmentation. After image only, for both settings, so candidate and reference see the same input.
- Reference (same everything, only the pretraining differs): ImageNet ViT-Large/16 at 224 px from timm (vit_large_patch16_224, ImageNet-21k then 1k), same pooling, same head.
- Head: MLP 1024 -> 256 -> 4 (ReLU, dropout 0.2), features standardised with mean/sd of the training disasters only, AdamW lr 1e-3, weight decay 1e-4, batch 512, 30 epochs, cosine, sqrt inverse class weights from the training disasters, seeds 0/1/2. No early stopping, no epoch chosen by any score.
- Training disasters as in the fires/michael settings with hurricane-matthew held out (validation). Decision per setting with rule 31.2 on Matthew macro-F1: SatMAE head vs ImageNet head. Test (michael; santa-rosa + socal) reported only: 3-seed ensembles, paired tile bootstrap, per-class F1 with supports, 3-class; the official numbers (0.405 / 0.410) are shown next to it for context and do not change.
- If kept for a setting: refit the head with Matthew in training (same recipe, 3 seeds) and report it as "SatMAE frozen + head" next to the official number, never instead.
- If the SatMAE checkpoint cannot be downloaded or loaded (key mismatch beyond the decoder/mask token), the experiment is recorded as not run, with the reason.
- Time limit: whatever is not finished by 22:30 Beirut on 13 Dec is recorded as not finished (31.29) and nothing partial is reported as a result.

### 31.21 Showcase full-data model: refit of the validated recipe (written 12 Dec 2026, 05:00 Beirut, before any of its runs)

The validated recipe for Michael on full data: post_only + ordinal head (31.14), Tier 3 data (31.15),
96 px crops as in the experts track (31.16-31.18), plus a wind expert averaged 50/50 with the
generalist (31.20). As in 31.3 and 31.12 (T2), it is refit with hurricane-matthew in training. Nothing in
this refit is chosen by any score.
- **Generalist F_s (s = 0, 1, 2):** `f_gen96_michael_s{s}`. Same flags as R96 but without
  `--val-disasters` and `--diag-tile-val`, as in T2: `crops96_full`, `--ordinal`, 12 epochs + SWA 9-12.
- **Wind expert W_s:** `f_wind96_michael_s{s}`. `--init-from` F_s's best.pt, 3 epochs, lr 1e-4, SWA over the
  3 epochs. Training uses only the wind disasters: hurricane-florence, hurricane-harvey, hurricane-matthew,
  joplin-tornado, moore-tornado, tuscaloosa-tornado. Michael (test) is never trained on.
- **Evaluation (one test pass):** 4-way flip TTA for every model; P = mean over s of (0.5 TTA(F_s) +
  0.5 TTA(W_s)).
- **This is the project's showcase full-data number, whatever its value.** It is reported next to the
  official 0.405 (10 disasters) and T2 0.470 (64 px, no expert), with paired tile-bootstrap CIs, and next to
  the generalist alone (mean of TTA(F_s)). None of these numbers replaces another by test score.

### 31.27 Showcase full-data model (31.21): result (13 Dec 2026, 20:13 Beirut)

Run exactly as 31.21 and scripts/jobs/showcase_full.csv on 13 Dec, 19:23-20:04, from checkout E (7d25dec):
generalists `f_gen96_michael_s0-2` (post_only, crops96_full, 18 training disasters incl. Matthew, 12 epochs,
SWA 9-12, ordinal), then wind experts `f_wind96_michael_s0-2` (--init-from the matching generalist, 3 epochs,
lr 1e-4, SWA over 3 epochs, trained on florence, harvey, matthew, joplin, moore, tuscaloosa only), 4-way flip
TTA on all six, P = mean over s of (0.5 TTA(F_s) + 0.5 TTA(W_s)). Nothing was chosen by any score.
Scored with scripts/showcase_score.py (reports/results/showcase_michael.json, .md), 10,000 Michael buildings,
paired tile bootstrap over 331 tiles, 1000 resamples.
- Showcase (generalist + wind expert, ensemble + TTA): macro-F1 0.456, 3-class 0.561, damage-F1 0.401,
  accuracy 0.609. Per class F1: no-damage 0.744 (n = 6527), minor 0.439 (n = 2288), major 0.278 (n = 854),
  destroyed 0.362 (n = 331).
- Generalist alone (ensemble + TTA of F_s): macro-F1 0.465, 3-class 0.578.
- vs official p3_final_michael (0.405): +0.051 [+0.036, +0.066]; 3-class +0.039 [+0.024, +0.056].
- vs T2 t2_c6ord_michael (0.470): -0.014 [-0.024, -0.005]; 3-class -0.022 [-0.035, -0.010].
Reported whatever its value; it does not replace the official 0.405 or the T2 0.470.
Reading: with Matthew in training the wind expert did not add to the generalist on the Michael test
(0.456 vs 0.465 generalist alone), unlike the Matthew-held-out experts track (31.20, +0.012). The expert
raises minor-damage recall but turns many no-damage buildings into minor (no-damage F1 0.776 -> 0.744).
The 96 px refit is also slightly below the 64 px T2. Both differences are test numbers and change nothing.

### 31.29 SatMAE frozen backbone (31.28): not kept in either setting (decided 13 Dec 2026, 20:25 Beirut; Matthew only)

Features extracted 20:12-20:24 (scripts/satmae_frozen.py; 85,273 buildings of crops64, post image, 224 px, fp16).
SatMAE checkpoint: fmow_pretrain.pth (SatMAE ViT-Large, fMoW-RGB, non-temporal, epoch 799, Zenodo record
7369797), loaded into timm vit_large_patch16_224: 294 encoder tensors, 104 decoder/mask_token keys dropped,
nothing missing or unexpected. Reference: timm vit_large_patch16_224.augreg_in21k_ft_in1k. Heads as in 31.28
(scripts/satmae_head.py, reports/results/satmae_frozen.json).
Matthew macro-F1 (10,000 buildings), seeds 0 / 1 / 2:
- michael (65,273 training buildings): SatMAE 0.244 / 0.239 / 0.242 (mean 0.242) vs ImageNet 0.259 / 0.257 /
  0.259 (mean 0.258). Diff -0.0165, margin 0.0022, 0/3 seeds above: not kept.
- fires (55,273 training buildings): SatMAE 0.186 / 0.183 / 0.182 (mean 0.184) vs ImageNet 0.259 / 0.257 /
  0.263 (mean 0.260). Diff -0.0762, margin 0.0027, 0/3 seeds above: not kept.
No refit is run. The test is scored next as report only (selection heads, 3-seed ensembles). Both frozen
heads are also far below the fine-tuned ResNet-18 references on Matthew (about 0.29-0.30), so frozen
ViT-L features are not competitive here whatever the pretraining; the official numbers do not change.
