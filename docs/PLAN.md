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
- [-] (dropped 12 Dec, no time) Human evaluation: all three of us label the 120 buildings in `reports/human_eval/label_buildings.html` (see `STAGE2_RESULTS.md`)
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

## Final phase, 10-12 Dec 2026 (deadline Sat 12 Dec 18:00 Beirut; rules in TECHNICAL_NOTES 30-31)

Machine: desktop-grpe19d, RTX 4060 Ti 8 GB, 64 GB RAM. Plan written 10 Dec 18:50.

| phase | what | runs | estimate | target end |
|---|---|---|---|---|
| 0 | finish the 12 mask runs; SWA (`--swa-last 4`) + tests; derived 64 px crops; ResNet-50 probe; rules written | 5 left | 1 h | Thu 19:30 |
| 1 | base, C2 inverse weights, C1 hazard (+ no-perimeter, fires), C3 mask 96 px (+ c96 reference), C4 ResNet-50, no-floods seeds 1-2; all 3 seeds x 2 settings, 12 epochs + SWA, Matthew validation | 43 | ~6 min per ResNet-18 run, ~12-15 per ResNet-50 run, +10% for crash retries: 6-7.5 h | Fri ~03:00 |
| 2 | decision from Matthew only (`xbd_damage.decide`), recorded before any test table; combination run if 2+ candidates kept | 0-6 | 0.1-0.8 h | Fri ~04:00 |
| 3 | final config per setting retrained with Matthew in training, 3 seeds, 12 ep + SWA; test once: per seed, ensemble, ensemble + 4-way flip TTA (official) | 6 | 1 h | Fri ~06:00 (target was Sat 12:00) |
| 4 | report material, docs, 1-page summary | - | 6-8 h | Fri evening, at the latest Sat 12:00 |

Drop order if behind: C4, combination, C1-noperim, SWA (-> 10 epochs, last epoch), no-floods seeds.

- [x] Phase 0 (done 19:38): mask runs finished (c96_michael_s2 lost to the 18:56 blue screen, rerun queued at the end);
      SWA tested; rules written (Sections 30-31 at 18:40, 31.4 at 19:35); ResNet-50 probe: fits easily
      (1.3 GB peak at batch 64 with AMP, no gradient accumulation needed), 51 ms/step vs 18-19 ms for
      ResNet-18, so about 2.7x slower; a ResNet-18 base run takes about 6 min (25 s/epoch + evaluation).
      Revised Phase 1 estimate: 30 ResNet-18 runs x 6 min + 6 ResNet-50 runs x 13 min + 4 no-floods runs
      x 7 min = about 4.8 h -> about 00:30 Friday, C1 after that if the hazard file arrives.
- [x] Phase 1: 9 candidates x 3 seeds x 2 settings + references, all sanity-checked (69 runs, 11 Dec 21:25)
- [x] Phase 2: michael = C6 ordinal, fires = base (`phase2_decision.md`, TECHNICAL_NOTES 31.14)
- [x] Phase 3: final models michael 0.405, fires 0.410, CIs vs base (`final_results.md`)
- [x] Phase 4 (done): final_results + figure, val_protocol, professor's feedback + limitations, one-page summary
- [ ] Phase 4 (open): EXPERIMENT_LOG / STAGE2_RESULTS entries for 10-12 Dec
- [x] Tier 3 data experiment: T1 (michael kept, fires not kept on Matthew), T2 full-data michael 0.470 (31.12/31.15)
- [x] Leave-one-event-out sweep: pooled 0.411 (`loeo_results.md`)
- [ ] Experts track: step 1 two views (31.16, running), step 2 wind expert (rule before it runs)
- [-] Human evaluation of the 120 buildings: dropped on 12 Dec (no time); label ambiguity is argued from the confusion structure and the literature instead

## Caveats to state honestly in the report

- Synthetic data in `xbd_damage.synth` is for pipeline testing only; no reported number may come from it.
- Subsampling per disaster changes the training set size, not the class mix; mention the cap used.
