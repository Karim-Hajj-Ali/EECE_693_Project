# Project plan and open tasks

Project: EECE 693 term project, topic 1 (post-disaster building damage assessment from pre/post satellite imagery).

## Design decisions (stage 1)

- **Task framing:** classify each building (given its footprint) into 4 ordinal damage classes. Localisation
  (finding footprints) is left for a possible extension, so our `damage_f1` is the xView2 damage score
  computed on ground-truth footprints, not the full challenge score.
- **Inputs:** a square crop around each building (1.5x its size, so surrounding context is kept) from both the pre
  and the post image, cached per disaster as `.npz` shards.
- **Evaluation:** whole disasters are held out for testing; validation is a tile-level split of the training
  disasters (no building from the same image appears on both sides). Metrics: macro-F1, xView2-style damage F1
  (harmonic mean of the 4 per-class F1s), accuracy, ordinal MAE, per-class and per-disaster breakdowns.
- **Models:** majority class and hand-crafted change features (logistic regression, gradient boosting) as classical
  baselines; ResNet-18 `post_only` (is the pre image useful?), `early` fusion (6 channels) and `siamese` late fusion.

## Experiments to run (record real results in `docs/EXPERIMENT_LOG.md`)

1. Classical baselines on a fixed held-out disaster.
2. `post_only` vs `early` vs `siamese`, same split and seeds.
3. Random split vs held-out-disaster split (quantify how much random splits overestimate).
4. Leave-one-disaster-out over several disasters.
5. Class-weighting (`--class-weights none|sqrt|inverse`) and crop context / size ablations.

## Open tasks (good small commits)

- [ ] Run EDA on real xBD and commit the figures to `reports/figures/`
- [x] Fill in `docs/EXPERIMENT_LOG.md` with the first baseline numbers
- [x] Grad-CAM / saliency maps for the siamese model (and post_only), `xbd_damage.gradcam`
- [x] Multiple seeds (3 per model) + confidence intervals, `xbd_damage.aggregate` (TECHNICAL_NOTES Section 16)
- [x] Robustness: 8 corruptions, colour matching, adversarial attacks (`xbd_damage.robustness`, Section 15)
- [ ] Label-noise training (10 / 20 / 40%), queue `extras`
- [x] Efficiency table: params, latency, memory per model (`xbd_damage.efficiency`, TECHNICAL_NOTES §14)
- [x] Multimodal plan: OpenStreetMap building tags / population density as extra inputs (check data availability at disaster time), see `docs/MULTIMODAL_PLAN.md`
- [x] Implement modality 1 (GHSL 2015 population, late fusion), runs A to D (Section 17, negative result)
- [ ] Optional: GHS-POP R2023A 100 m check, hazard-intensity modality (plan Section 7)
- [ ] Test the flood/major-damage hypothesis directly (retrain without flood disasters or reweight)
- [x] Uncertainty: 3-seed deep ensembles, ECE / NLL / Brier, reliability and risk-coverage (Section 16)
- [x] Failure analysis by building size, tile edge and image metadata (Section 18)
- [ ] Human evaluation: all three of us label the 120 buildings in `reports/human_eval/label_buildings.html` (see `STAGE2_RESULTS.md`)
- [ ] Optional: footprint localisation with a segmentation network
- [ ] Gantt chart and per-member contribution table for the report

## Caveats to state honestly in the report

- Synthetic data in `xbd_damage.synth` is for pipeline testing only; no reported number may come from it.
- Subsampling per disaster changes the training set size, not the class mix; mention the cap used.
