# Causal tracking and sensor reliability implementation plan

**Goal:** Measure and reduce per-frame localization error without making every
frame a mapping keyframe. Preserve the original DROID uncertainty/affine model,
Flow4D backend, default behavior, single environment and disabled global BA.

## Design and constraints

- Reuse the existing MotionFilter features and PoseTrajectoryFiller solver.
  Causal local pose estimation may use only the current image and two past
  keyframes. It cannot read final/future keyframes or dataset GT.
- Non-keyframes use a temporary video slot and motion-only BA. Restore its
  contents and counter on success or failure. Persistent keyframe state must
  stay unchanged; mapping messages/keyframe selection are unchanged.
- Record every input's status: warmup, tracked keyframe, tracked local, failed.
  Warmup poses are null, not GT or extrapolated successes. Keep final/filler
  trajectories separately. Report causal coverage and actual RPE frame pairs.
- Write journal/metadata under `observability/`; solver/state helpers under
  `tracking/`. No second frontend, pipeline, network or renderer.
- Separately test a conservative sensor-depth edge/hole reliability filter.
  It gates only the frontend depth prior, not RGB mapping or motion candidates.

## Task 1: Causal pose path

- [x] CPU RED→GREEN: past-only reference selection, scratch-slot restoration
  including exceptions/capacity errors, immutable per-frame journal/statuses.
- [x] Add causal mode to existing filler; reuse already computed features.
  Integrate opt-in `tracking.causal_tracking` in Tracker and fail-aware joins.
- [x] Evaluate retained causal journal by explicit IDs and SE(3), no scale fit.
  Distinguish warmup/failure and compare offline trajectories on the same IDs.
- [x] GPU short run: verify sparse keyframe IDs/poses stay unchanged, no
  temporary-slot state leaks, journal contains every input and past-only refs.

## Task 2: Depth reliability ablation

- [x] CPU RED→GREEN: reject invalid/edge neighborhoods, retain smooth surfaces,
  keep default raw-sensor behavior and backend observations unchanged.
- [x] Add opt-in `tracking.sensor_depth_filter: edges` with early validation.
- [x] Compare learned / sensor / filtered-sensor under identical causal
  tracking, first140 inputs/seed43. Retain trajectories, config, source hashes,
  per-frame timing/status and peak memory. Expand promising variants to full439
  and multiple seeds; do not adopt a variant that trades worse ATE for RPE.

## Review focus and acceptance

Check temporary-slot contamination of next keyframe initialization, CUDA/CPU
index placement, exceptions, warmup coverage, future-frame access and incorrect
offline/causal comparisons. Match frame IDs, geometry, seed and local budgets.
Only compare reconstruction after localization is stable. Original Flow4D
matched reconstruction/tracking remains pending and must not be substituted.

## Evidence / execution record

Starting HEAD `3a643e7`. The fixed-final-keyframe interpolation diagnostic gives
140-frame sensor RPE .003674m versus existing filled .012518m, with ATE .018710
versus .018095m. This is a diagnostic using future frames, not an online result.
Implementation defaults remain off until actual causal evidence is collected.

- Completed: three short seeds of learned/reliable-sensor, full439 seed43 for
  learned/raw-sensor/reliable-sensor. Full causal ATE .040535→.028847m and RPE
  .012451→.010108m relative to raw sensor; learned control still wins RPE.
- Real CUDA RED→GREEN found/corrected unintended source-depth upsampling in
  temporary motion-only BA. Whole video state is checked exactly after solves.
  Sensor reference disparity overrides are temporary and restored on errors.
- Single-reference and robust PnP variants were tested and discarded; no extra
  tuning modes remain. PnP prototype source retained with its ignored output.
- Complete journals, per-frame curves/CSV, source identities and reports saved.
  Shared Flow4D GPU smoke/source integrity passed. 93 tests/activation pass;
  fresh independent review found no blockers. No new default or joint acceptance.
- Next work remains cross-view reliability and better local precision; full
  original Flow4D/reconstruction comparisons are not superseded by these runs.
