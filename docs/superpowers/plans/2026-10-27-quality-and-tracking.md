# Reconstruction quality and tracking evaluation plan

**Goal:** Test the authorized quality changes (1, 3, 4, 5) while reporting
reconstruction and localization together, without changing DROID-W tracking.

## Constraints

- Keep the original DROID-W uncertainty/affine/local-BA frontend and one-way
  poses. No loop closure or global BA. Keep 1050/50/1500 iteration budgets.
- Original Flow4DGS: compare reconstruction **and** tracking. Original DROID-W:
  compare tracking. Do not use the old mixed-map prototype as either original.
- Match sequence, input frame IDs, calibration, seed, evaluation masks,
  exposure convention and before/after refinement. Report runtime and memory.
- ATE: rigid SE(3), meters, no fitted scale. RPE: translation meters and
  rotation degrees, with the actual frame-pair interval recorded.
- Distinguish causal online poses, final keyframe poses and offline-filled
  full trajectories. A fixed-pose replay inherits its input trajectory; a
  backend-only improvement cannot establish better tracking.

## Task 1: Paired evaluation

- [x] Add CPU tests for rigid gauge invariance, visible scale error, duplicate
  frame rejection, frame association, RPE intervals and original Flow4D JSON.
- [x] Implement `src/flow_droid/evaluation/trajectory.py`: explicit frame-ID
  association, rigid alignment, ATE/RPE and per-frame errors. GT is evaluation
  only; no optimizer or tracker receives it.
- [x] Export actual rendering poses and ATE alongside each reconstruction
  phase. Report null with a reason if GT is unavailable.
- [x] Add `scripts/evaluate_run.py` for DROID-W/Flow-Droid outputs and original
  Flow4D `plot/trj_final.json`, preserving source hashes and pose provenance.
- [x] Re-evaluate retained runs. Document unavailable matched baselines rather
  than substitute historical numbers or scale-fitted ATE.
- [ ] Run a matched original Flow4D reconstruction/tracking baseline; its
  aggregate rendering results alone lack evaluated frame IDs.

## Task 1b: RGB-D tracking prior diagnostic

User requested an actual improvement after the paired evaluation null result.
The baseline frontend ignores sensor depth and uses predicted metric depth.
Diagnostic Sim(3) scale 1.3377 reduces residual from .04052 to .01709m (not
the accepted SE(3) metric). Test `tracking.depth_prior: sensor` independently,
keeping uncertainty/affine, gamma_depth and local BA unchanged. Invalid sensor
depth stays zero/unconstrained; skip the monocular depth network. Default
remains `learned`; tracker-only and shared Flow4D are supported. GT is never
used by the prior. First run the same 140-frame seed43 tracker-only experiment;
if tracking improves, evaluate reconstruction separately before adopting it.

Status: sensor-depth input and matched RGB/depth rectification implemented.
Three-seed 140-frame and seed43 439-frame tracking trials improve ATE, but
translation RPE regresses. Keep this opt-in; no default adoption. Increased
depth-prior weight, shorter keyframe interval and scale-only predicted-depth
calibration did not pass both metrics. The unsuccessful scale-only prototype
was archived with its run and removed from live code.

Causal per-frame estimation and local edge/hole reliability are now implemented
and evaluated in `2026-10-27-causal-tracking.md`. Sparse map keyframes remain
unchanged; causal and offline trajectories are independently recorded. Next is
cross-view depth/visibility consistency within original uncertainty-aware local
BA. Do not introduce map feedback or replace DROID's uncertainty model. Accept
only when both ATE/RPE meet the matched baseline and reconstruction is stable.

## Task 2: Exposure consistency (item 1)

- [ ] Verify persistent exposure optimizer state and historical-frame gradient
  handling; use a fixed anchor and reliable static observations for fitting.
- [ ] Test consistent exposure application in online mapping and refinement.
  Report raw and corrected RGB metrics separately. Existing exposure is
  already active; extra post-hoc fitting alone has negligible headroom.

## Task 3: Error attribution (item 3)

- [ ] Report RGB error by depth validity, opacity, uncertainty and boundaries.
- [ ] Test targeted insertion only with reliable geometric support and a
  missing-coverage/detail explanation. Missing sensor depth alone is not a
  birth criterion: most high-error invalid-depth pixels already have coverage.

## Task 4: Backend uncertainty use (item 4)

- [ ] Independently test correspondence quality from forward/backward flow,
  measured depth and visibility. Keep high-U RGB supervision; U is a motion
  candidate prior, not reconstruction invalidity or semantic ground truth.
- [ ] Verify motion compensation, stopped-object persistence and temporal-row
  alignment before introducing dynamic promotion. No frontend feedback.

## Task 5: Lightweight quality/efficiency trials (item 5)

- [ ] Test motion-aware contribution scoring inspired by FastGS, selective
  depth-supported births inspired by ConeGS, and depth/scale initialization
  inspired by EDGS separately. Do not label adaptations as paper reproductions.
- [ ] Fix or record stochastic birth sampling. Run individual ablations at
  matched budgets, then combine only demonstrated beneficial changes.
- [ ] Run short matched trials, then full sequences with three seeds. Retain
  trajectories, per-frame reconstruction errors, configurations, code hashes,
  timing and memory. A single training-view PSNR is not surface accuracy.

## Execution record

- Existing feature branch: `feature/u2d-flow4d`; reference HEAD `a24d8fb`.
- Current DROID built-in evaluation fits scale. New reports must be independent
  and leave historical evidence unchanged.
- Original Flow4D source is read-only. Archived efficient-SLAM outputs are not
  automatically accepted as original Flow4D baselines.
- Task 1: 10 CPU regressions RED→GREEN; actual 110-frame GPU lifecycle and
  fresh 140-frame DROID-W tracker-only control completed. Fresh review's three
  findings reproduced and fixed. See paired-evaluation-2026-10-27.md for results.
- Tasks 2–5 remain pending experiments; this evaluation change does not claim
  an exposure, uncertainty or Gaussian allocation gain.
- Mapping-quality follow-up: optional persistent/consistent exposure, weaker
  isotropy and corrected expected-depth supervision implemented and tested at
  fixed DROID poses; see `2026-10-27-map-quality.md` and the experiment report.
  Initial training gains do not establish held-out RGB improvement. Defaults
  stay unchanged; full-sequence/multiple-seed acceptance, dynamic uncertainty
  calibration and Gaussian allocation trials remain pending.
- Task 1b: implemented opt-in measured-depth input, matching depth rectification,
  cache/source contracts and early config validation. Three-seed short tracking,
  full439 seed43 and two18-node replay pairs retain evidence. ATE and map quality
  improve but RPE fails acceptance; default is unchanged. Scale-only prototype
  archived/removed. Final83 tests, activation and final-code GPU smoke pass.
  See `docs/experiments/depth-prior-2026-10-27.md`.
