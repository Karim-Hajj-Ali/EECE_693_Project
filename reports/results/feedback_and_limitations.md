# Professor's feedback -> what we did, and limitations (updated 12 Dec, after Phase 3 and the Tier 3 experiment)

## Professor's feedback -> what we did

**Validation on a held-out disaster.** The comment was that choosing epochs and settings on random
tiles of the training disasters does not tell us how a model does on a disaster it has never seen.
We fixed hurricane-matthew as the validation disaster on 5 Dec, before any run with that setup, and
never trained on it for a decision (leakage asserts in `make_datasets`, split recorded in every
results.json). The old tile validation is still recorded inside the same runs but chooses nothing.
Result: Matthew estimates the *level* of performance on an unseen disaster far better than the tiles
(about 0.24-0.32 vs 0.65-0.69, with test at 0.28-0.36), but per-run *epoch* choice on Matthew was noise
(flat curves, epoch 1 picked in several runs, Spearman with test -0.67 on michael), so from 10 Dec
epochs are fixed (12 epochs + SWA of the last 4) and Matthew only compares variants (mean of 3 seeds).
See `val_protocol.md` and TECHNICAL_NOTES Sections 29-31.

**Repeated seeds.** Every model, candidate and final config is trained with seeds 0, 1 and 2 and
reported as mean +- sd; test differences come with paired tile-bootstrap 95% CIs (tiles resampled,
not buildings, because buildings on one tile share imagery). Keeping a candidate required beating the
base on Matthew by more than the seed spread and in at least 2 of 3 seeds (rule written before the
runs). Phase 2 outcome: 9 candidates x 2 settings, one kept (C6 ordinal head, michael, by a margin of
0.0007); fires stayed on the base configuration (`phase2_decision.md`). Final models (ensemble + flip TTA):
michael 0.405, fires 0.410, +0.039 and +0.031 over the base with CIs excluding 0 (`final_results.md`).

**Flood hypothesis.** We tested whether the three flood disasters confuse the major-damage class by
retraining without them, 3 seeds, paired CIs per seed (`nofloods_seeds.md`). Major-damage F1 rises in
5 of 6 runs (siamese +0.067 on average), but minor-damage F1 falls and macro-F1 does not change
beyond the noise (post_only -0.003, siamese +0.009). Answer: flood labels do teach a different look of
"major", but dropping a third of the training disasters is not a net win.

**SatMAE (not done) and why.** A satellite-pretrained backbone (SatMAE) was suggested. We did not run
it. *To verify against the SatMAE paper and its released code before submission:* the public SatMAE weights are ViT-L models pretrained on fMoW at a different resolution and band
setup, which do not fit the 8 GB GPU at our batch size without a separate fine-tuning pipeline
(input size, patching, multi-temporal pairs), and there was no time to validate it on Matthew under
the same rules as the other candidates. Comparing it without that validation would have repeated the
mistake the first comment was about. We list it as the first item of future work.

## Limitations and future work

- **Few minor/major buildings in the fire test set** (about 150 minor and 100 major of 20,000), so
  the 4-class macro-F1 on the fires is driven by two noisy classes; we report the 3-class score
  (no / damaged / destroyed) and support counts next to it.
- **One validation disaster for two kinds of test.** Matthew (a hurricane) tracked the hurricane test
  but not the wildfire test: with Tier 3 data, Matthew said the fire model got worse (-0.032) while the
  fire test improved (+0.067, CI [+0.053, +0.083]). The rule kept the decision; the fix is a held-out
  disaster of each type (`val_protocol.md`). Matthew also holds most minor-damage training examples, so
  holding it out starves that class; the final models are retrained with it.
- **Small model changes cannot be ranked reliably.** Neither Matthew nor the tiles rank candidates that
  differ by 0.01-0.03 the way the test does (Spearman -0.31 / -0.22). The decision rule's margin is what
  keeps the conclusions sound.
- **The data matters more than the model.** Adding the 9 xBD Tier 3 disasters raised michael's test
  macro-F1 by +0.121 (minor-damage F1 0.08 -> 0.37). None of the 9 model changes moved Matthew by more
  than +0.013 (`tier3_results.md`).
- **Minor/major are the hard classes, and the hard part is the boundary with "no damage".** On michael,
  94.5% of errors involve minor or major, but only 12% are minor <-> major swaps. Most are no-damage <->
  minor, the visually most ambiguous boundary (`final_results.md`).
- **Hazard context and label leakage:** the wildfire perimeters are drawn around the burned area,
  close to a label proxy; fire results with this context are always shown with and without them.
- **Leave-one-event-out** evaluation (every disaster held out once) gives a wider view than two test
  settings; it runs last, with one seed (TECHNICAL_NOTES 31.7). It is a literature comparison, not our
  official number.
- **Class imbalance:** focal loss was tried (C5, not kept); per-class decision offsets chosen on a
  held-out disaster and hard-example oversampling remain to be tried, now with the Tier 3 minor/major data.
- **Disaster-type experts:** a generalist + per-type specialist (fine-tuned from it, averaged with it),
  compared fairly against two generalists.
- **Change-aware heads** (difference / attention between pre and post features) with longer training.
- **Single-domain batch norm** (per-disaster BN statistics, AdaBN at test time) and calibration
  (temperature scaling fitted on Matthew).
- **SatMAE / satellite-pretrained backbones**, validated on Matthew like every other change.
- **Hardware:** the training PC had random python.exe crashes and two blue screens; every run resumes
  from its last finished epoch and is sanity-checked, but GPU kernels are not deterministic, so a
  rerun of the same seed differs slightly (measured with the runs redone on 10 Dec).
