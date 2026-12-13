# AI work log, Sunday 13 Dec 2026 (Karim Zarzour's training PC)

Tool: Claude (Anthropic), a Claude Code cloud session running on Karim Hajj Ali's Claude account, used by
Karim Zarzour. The session read files on Karim Zarzour's PC (desktop-grpe19d) through the Claude desktop
app's folder access, computed in its own cloud container on copies of those files, and made the commits
from the PC's `push_repo` checkout (commit author: Karim Zarzour). Briefing: EECE693_PC_brief_13Dec.pdf
(written by Karim Zarzour's Claude session), with EECE693_handoff_12Dec.pdf and
EECE693_overnight_changes_and_results_13Dec.pdf as context. Times are Beirut time.

Limits followed: no training, no TTA run, no AdaBN, no new experiment; nothing chosen on a test disaster;
no change to the official numbers or final_results.md; no .npz / .pt pushed; nothing pushed to main or to
wip-showcase-adabn.

| time | what | decision and why | how to check |
|---|---|---|---|
| 18:46 | Read the PC brief, the 12 Dec hand-off, the overnight brief and neighbour_decide.pdf | The PC brief is the task: apply the pre-registered rule 31.23 to the fires, record it, push in small commits | the three PDFs |
| 18:50 | Checked `push_repo`: HEAD on `matthew-val`, working tree has no wip files (no adabn.py / test_adabn.py); listed the run folders | The run files the brief needs all exist (`p1b_base_fires_s0-2` val + test predictions, `p3_final_fires_s0-2` TTA probabilities) | `xbd_work\runs\p1b_base_fires_s*`, `p3_final_fires_s*` |
| 18:58 | Created `scripts/neighbour_decide.py` from the brief's appendix; ran the `neighbour_smooth.py` self-check | Copied exactly (identical to neighbour_decide.pdf apart from whitespace, checked by a diff); self-check prints ok | `python scripts/neighbour_smooth.py` |
| 19:01 | Ran the decision only (no `--test`) on Matthew | lambda 0 = 0.293; 0.1 = 0.293; 0.2 = 0.292; 0.3 = 0.292; 0.5 = 0.289. lambda* = 0.1, diff -0.0004, margin 0.0145, 2/3 seeds above: **not kept** (rule 31.2 (a) fails). The lambda = 0 mean (0.293) equals the fires Matthew reference in the Tier 3 decision (31.15), a consistency check on the files | `reports/results/neighbours_v1_fires_decision.json` (decision fields) |
| 19:02 | Wrote TECHNICAL_NOTES 31.26 (not kept) before any test score was computed | Rule 3 of the brief: the decision is written down first. Before this, the test files had only been opened to read their keys and building counts | `docs/TECHNICAL_NOTES.md` 31.26 |
| 19:02 | Scored the test as report only at lambda 0.1 (`--test`) | Selection models, 3-seed ensemble, no TTA: 0.379 -> 0.380, +0.0016 [+0.0004, +0.0027] (paired tile bootstrap, 596 tiles); 3-class +0.0026 [+0.0009, +0.0045]; per-class F1 with supports in neighbours.md. Gain comes only from no-damage; minor (n = 147) and major (n = 95) do not move. Not used for anything | `reports/results/neighbours_v1_fires_decision.json` (`test_selection_models`) |
| 19:02 | Also ran `--final` once by mistake (the brief says `--final` only if kept) | Final models + TTA at lambda 0.1: 0.410 -> 0.413, +0.0027 [+0.0014, +0.0038]. Recorded here for transparency only; it is not a result, it is not in the committed JSON, and the official 0.410 stays | this row |
| 19:05 | Re-computed the official numbers from the PC's prediction files with `xbd_damage.final_report` | Michael 0.4053 (3-class 0.522), fires 0.4102 (3-class 0.551); CIs vs the Phase 1 base +0.039 [+0.021, +0.056] and +0.031 [+0.022, +0.040]; confusion matrices identical to final_results.md. The Michael neighbour decision (31.24) also reproduces exactly with the new script | re-run `final_report.group` / `compare` on `p3_final_*` and `p1b_base_*` |
| 19:10 | Ran the full pytest suite (Python 3.13, torch 2.15 CPU, with opencv and rasterio) | 94 passed, 0 skipped (91 existing + 3 new) | `pytest -q` |
| 19:12 | Added `tests/test_neighbours.py` | The new script is tested before it goes to matthew-val (team rule): smoothing math, rule 31.2, the decision reads only val files, fire tile ids are made unique per disaster | `pytest -q tests/test_neighbours.py` |
| 19:15 | Updated `reports/results/neighbours.md` with the fires grid, verdict and report-only test numbers | Same layout as the Michael part; per-class F1 with supports (rule for the fires) | `reports/results/neighbours.md` |
| after 19:15 | Committed in small commits on `matthew-val` from the PC's `push_repo` (reset to `origin/matthew-val` first) and pushed | Five commits, in this order: code, tests, decision (TECHNICAL_NOTES 31.26 + decision JSON), test numbers, this log. Pushed 19:16 (97e6748..5b61f5f) | `git log origin/matthew-val` |
| 19:16-19:25 | Re-checked everything on the PC's own Python (`EECE_693_Project\.venv`), not on copies | Matthew decision (fires) reproduces exactly (means 0.2933 / 0.2929 / 0.2923 / 0.2920 / 0.2887, lambda* 0.1, diff -0.0004, margin 0.0145, 2/3, not kept); report-only test JSON identical to the committed one, bootstrap included; Michael decision (31.24) reproduces; official Michael 0.4053 / fires 0.4102, 3-class, per-class F1, confusion matrices and CIs vs Phase 1 base identical to final_results.md. Full pytest on the PC: 93 passed, 1 skipped (tests/test_phase1.py:119 needs rasterio, not installed in the PC venv); the cloud copy's 94/0 had rasterio | `pytest -q`; `scripts/neighbour_decide.py --setting fires` and `--setting michael`; `xbd_damage.final_report.group/compare` on `p3_final_*` vs `p1b_base_*` |
