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
- [x] Label-noise training (10 / 20 / 40%), 3 seeds, queue `extras` (TECHNICAL_NOTES Section 23)
- [x] Efficiency table: params, latency, memory per model (`xbd_damage.efficiency`, TECHNICAL_NOTES §14)
- [x] Multimodal plan: OpenStreetMap building tags / population density as extra inputs (check data availability at disaster time), see `docs/MULTIMODAL_PLAN.md`
- [x] Implement modality 1 (GHSL 2015 population, late fusion), runs A to D (Section 17, negative result)
- [ ] Optional: GHS-POP R2023A 100 m check
- [x] Hazard-footprint and terrain modality: layers, fusion runs (3 seeds x 2 settings x 2 variants) and per-feature check (Section 20)
- [x] Backbones (ResNet-34/50, MobileNetV3, EfficientNet-B0) and efficiency with energy on the RTX 3060 (Section 27)
- [x] Test the flood/major-damage hypothesis directly, retrained without the flood disasters (Section 24)
- [x] Test-time batch-norm adaptation (Section 19), pretrained vs scratch (Section 21)
- [x] Random split vs held-out disaster (Section 25), learning curve (Section 26)
- [x] **Validation on hurricane-matthew** (fixed 5 Dec 2026, TECHNICAL_NOTES Section 29): siamese, post_only,
      early, 3 seeds x 2 settings (queue `mval`, done 6 Dec), 2 more no-floods seeds on the old setup
      (queue `nofloods_seeds`, done 6 Dec); report `xbd_damage.val_protocol`
- [ ] Commit everything since 5 Dec to `matthew-val` (Karim H., 9 Dec); merging into main waits until we agree
- [ ] Mask runs on 96 px under matthew validation, 12 runs, about 5 h (queue `mval_mask`, Karim Z.'s laptop,
      night of 9 Dec, after pulling the commit: `-CopyResults` only exists from that commit on; crops at
      `D:\xbd_work\crops96`), then `xbd_damage.mask_check` and `footprint_analysis`
- [ ] Report and poster (due Sunday 13 Dec, midnight)
- [x] Final refit with matthew included (`--select-last`): michael post_only 8 epochs, fires early 6 epochs
      (`run_queue.ps1 -Set refit`, done 6 Dec, michael 0.357 ± 0.018, fires 0.380 ± 0.015)
- [ ] Footprint mask channel + 128 px crops, siamese, 3 seeds x 2 settings x (mask, no mask), queue `mask`,
      then `xbd_damage.footprint_analysis` by building size and crowding (TECHNICAL_NOTES Section 28)
- [x] Uncertainty: 3-seed deep ensembles, ECE / NLL / Brier, reliability and risk-coverage (Section 16)
- [x] Failure analysis by building size, tile edge and image metadata (Section 18)
- [ ] Human evaluation: all three of us label the 120 buildings in `reports/human_eval/label_buildings.html` (see `STAGE2_RESULTS.md`)
- [ ] Optional: footprint localisation with a segmentation network
- [ ] Gantt chart and per-member contribution table for the report

## Future work (listed in the report)

- Minor/major handling: focal loss, inverse class weights, oversampling, CutMix, per-class thresholds set on matthew
- A change-aware head with longer training
- Single-disaster batches + AdaBN + SWA
- Final combined model (ResNet-50 + mask + hazard context), each part validated on matthew first, with flip TTA
  and ECE before and after; the hazard context needs a perimeter that isn't a label proxy (Section 29)
- Leave-one-disaster-out sweep (queue `lodo`, 18 runs)
- A backbone pretrained on satellite imagery (SatMAE)
- Better calibration of the final michael model (ECE 0.178), e.g. temperature scaling fitted on matthew

## Caveats to state honestly in the report

- Synthetic data in `xbd_damage.synth` is for pipeline testing only; no reported number may come from it.
- Subsampling per disaster changes the training set size, not the class mix; mention the cap used.
