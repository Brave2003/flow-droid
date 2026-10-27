# Mapping quality implementation and experiment plan

**Goal:** Improve Flow4D reconstruction at fixed poses and iteration budgets,
retaining DROID-W tracking, dynamic reconstruction, source fidelity and logs.

## Constraints and evaluation

- No frontend feedback, loop/global BA or new environment/renderer.
- Same final reliable-sensor video/U, measured rectified RGB-D, 140-frame time
  horizon,18 mapped frames,1050 initialization +17×50 map steps +1500 refine.
- A per-model sampling seed controls both uniform and stratified birth sampling
  through a local NumPy generator (no process-global Open3D seed). Verify repeated
  birth samples; do not promise bitwise CUDA determinism or fixed topology.
- Separate before/after refinement. Original masked raw PSNR and raw/expected
  depth remain unchanged; additionally report full and masked observed-image
  PSNR using the image formation model actually optimized in each stage.
  Reference offset refinement optimizes raw RGB (identity exposure); consistent
  refinement optimizes exp(a)*RGB+b. Never fit exposure during evaluation.
- Report static/dynamic **candidate** areas, invalid-depth RGB error, opacity,
  counts, timings, memory and SE(3) ATE/RPE for actual mapping cameras. Fixed
  replay inherits localization; no backend-only tracking gain is claimed.
- Training-view improvements do not establish novel-view/3D surface accuracy.

## Task 1: Controlled sampling and evaluation

- [x] RED→GREEN actual RGB-D birth repeatability with optional sampling seed.
  Preserve original unseeded behavior when the option is absent.
- [x] Add observed/raw diagnostics and image-formation metadata to evaluation;
  null unsupported masks. Validate reference-after-refine identity exposure.
- [x] Record the effective seed, source hashes and model/optimizer state.

## Task 2: Independent opt-in backend changes

- [x] Persistent online exposure Adam: first camera is fixed; subsequent cameras
  registered once; clear all exposure gradients per iteration, including
  randomly revisited historical frames. Preserve reference optimizer by default.
- [x] Optional consistent exposure refinement, requiring persistent exposure;
  same observed-image objective and optimizer state across online/refine.
- [x] Optional isotropic regularizer weight (default10), test1 independently.
  No changes to poses, temporal parameters, birth policy or iteration budgets.
- [x] Meaningful CPU/GPU regressions for anchor, optimizer continuity, stale
  history gradients, refinement gradients and default compatibility.

## Task 3: Controlled runs and acceptance

- [x] Run baseline, persistent exposure, consistent refinement and weaker
  isotropy separately on the identical video and sampling seed. Keep all outputs.
- [x] Compare PSNR/SSIM, raw and expected depth, error groups, Gaussian counts,
  time/memory and inherited ATE. Retain renders and per-frame errors.
- [x] Same-start refinement fork controls isolate exposure/depth and weaker
  isotropy; retain topology, Adam state and selected training views.
- [ ] Longer/multiple-seed acceptance remains deferred: held-out RGB has no
  convincing gain; normalized depth alone sacrifices coverage. Defaults stay.
- [x] Fresh read-only review,103 tests and activation. The review's stage-
  relabel risk was reproduced/fixed. Update workspace source lock after commit.

## Task 4: Generalization and geometry diagnostics

- [x] Evaluate all122 non-training mapping frames at fixed offline-filled poses.
  Linear offset/log-exposure interpolation with endpoint hold; no parameter
  fitting or GT poses in rendering. Keep causal/localization labels separate.
- [x] Restore one before-refine map and its named optimizer moments for exact
  initial-state refinement forks. This is not online SLAM resume. Guard unknown
  photometric stage and evaluation-only optimization/save attempts.
- [x] Investigate raw depth/expected depth divergence. Optional expected-depth
  mode must be used consistently in depth loss and insertion depth comparison.
- [x] Native opacity backward is absent: use a white-RGB-over-black pass only
  for expected-depth training; preserve native forward alpha and supply the
  correct alpha derivative through supported RGB backward. Validate real CUDA
  opacity invariance and z gradient before accepting experiments. Report the
  additional render cost; do not install or modify the native renderer package.

## Execution findings

- Initial four arms complete. Training improvements do not transfer strongly
  to held-out input frames (PSNR gains <.1dB in this first controlled matrix).
- CUDA atomic/topology differences remain despite identical first births; use
  same-checkpoint forks for stronger refinement attribution.
- Original expected-depth trial had an incomplete opacity gradient and was
  stopped/marked invalid. Only corrected-alpha-gradient runs are admissible.
- External tasks share GPUs0/3; their wall times do not establish speed gains.
- Expected-depth coverage deteriorates; consistent exposure gains do not carry
  over to held-out RGB. No algorithm promotion or new localization claim.
- Evidence: `docs/experiments/map-quality-2026-10-27.md`; diagnostic artifacts
  under `Outputs/flow4d_quality_diagnostics_20261027/`.

## Initial evidence

Current online exposure Adam is rebuilt per node and includes only its window;
random history views may receive uncleared gradients. Offset refinement uses
raw RGB despite stored online exposure. Isotropy weight10 is hardcoded in map
and refinement. These are hypotheses/implementation findings, not proven gains.
No extra post-hoc exposure fitting or larger time model is proposed.
