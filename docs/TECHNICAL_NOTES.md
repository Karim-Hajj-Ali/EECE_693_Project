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
